"""The dashboard: one web page and a small JSON API, served from the bot's own event loop.

    GET  /                                    the page (dashboard.html)
    GET  /api/state                           everything the page shows; it polls this every second
    POST /api/settings                        {"model": ..., "play": {"mode": "search"}, "max_games": 1, ...}
    POST /api/challenge                       {"username", "minutes", "increment"} or {"username", "days"},
                                              plus "rated" and "color"
    POST /api/challenge/{id}/accept|decline|cancel
    GET  /api/bots[?refresh=1]                the bots online on Lichess (cached a minute), with our record
    POST /api/bots/challenge                  {"usernames": [...], plus the terms as for /api/challenge}
    POST /api/game/{id}/resign|abort

It can start and resign games, so it listens on localhost unless told
otherwise. Every request must address it by an IP address, "localhost" or a
name given with --allow-host (which stops DNS-rebinding pages), and every change
must be a JSON POST from its own origin (which stops other pages from
submitting forms to it).
"""

import asyncio
import ipaddress
import logging
import re
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from .lichess import CLOCK_LIMITS, DAYS, LichessError

log = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("dashboard.html")
USERNAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,29}$")
MAX_AT_ONCE = 20  # bots challenged by one click


def challenge_terms(data: dict) -> dict:
    """rated, color, minutes, increment and days from a challenge request; ValueError if they won't do."""
    color = data.get("color", "random")
    if color not in ("random", "white", "black"):
        raise ValueError("color must be random, white or black")
    rated = data.get("rated", False)
    if not isinstance(rated, bool):
        raise ValueError("rated must be true or false")
    days = minutes = increment = None
    if data.get("days") is not None:
        days = data["days"]
        if days not in DAYS:
            raise ValueError(f"days per move must be one of {sorted(DAYS)}")
    else:
        minutes, increment = data.get("minutes"), data.get("increment")
        if not isinstance(minutes, (int, float)) or round(minutes * 60) not in CLOCK_LIMITS:
            raise ValueError("minutes must be ¼, ½, ¾, 1, 1½ or a whole number up to 180")
        if not isinstance(increment, int) or not 0 <= increment <= 60:
            raise ValueError("increment must be 0 to 60 seconds")
    return {"rated": rated, "color": color, "minutes": minutes, "increment": increment, "days": days}


def host_allowed(host_header: str, extra: set[str]) -> bool:
    host = urlsplit(f"//{host_header}").hostname or ""
    if host == "localhost" or host in extra:
        return True
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def make_app(bot, allow_hosts: set[str] = frozenset()) -> web.Application:
    @web.middleware
    async def guard(request: web.Request, handler):
        if not host_allowed(request.host, allow_hosts):
            return web.json_response({"error": f"host {request.host!r} not allowed; see --allow-host"}, status=403)
        if request.method == "POST":
            if request.content_type != "application/json":
                return web.json_response({"error": "send JSON"}, status=415)
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.host:
                return web.json_response({"error": "cross-origin request refused"}, status=403)
        try:
            return await handler(request)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except LichessError as e:
            return web.json_response({"error": f"Lichess said: {e.message}"}, status=502)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return web.json_response({"error": f"couldn't reach Lichess: {e!r}"}, status=502)

    async def page(request):
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    async def state(request):
        return web.json_response(bot.state(), headers={"Cache-Control": "no-store"})

    async def body(request) -> dict:
        try:
            data = await request.json()
        except ValueError:
            raise ValueError("body is not valid JSON") from None
        if not isinstance(data, dict):
            raise ValueError("body must be a JSON object")
        return data

    async def settings(request):
        bot.update_settings(await body(request))
        return web.json_response({"settings": bot.settings.to_json()})

    async def challenge(request):
        data = await body(request)
        username = str(data.get("username", "")).strip()
        if not USERNAME.match(username):
            raise ValueError("that isn't a Lichess username")
        ch = await bot.challenge(username, **challenge_terms(data))
        return web.json_response({"challenge": ch})

    async def bots(request):
        await bot.online_bots(max_age=0 if request.query.get("refresh") else 60)
        return web.json_response(bot.bots_view(), headers={"Cache-Control": "no-store"})

    async def challenge_bots(request):
        data = await body(request)
        usernames = data.get("usernames")
        if not isinstance(usernames, list) or not usernames:
            raise ValueError("pick at least one bot")
        if len(usernames) > MAX_AT_ONCE:
            raise ValueError(f"at most {MAX_AT_ONCE} bots at once")
        if not all(isinstance(u, str) and USERNAME.match(u) for u in usernames):
            raise ValueError("that isn't a list of Lichess usernames")
        return web.json_response(await bot.challenge_bots(list(dict.fromkeys(usernames)), **challenge_terms(data)))

    async def challenge_action(request):
        challenge_id, action = request.match_info["id"], request.match_info["action"]
        if action == "accept":
            await bot.accept(challenge_id)
        elif action == "decline":
            await bot.decline(challenge_id, (await body(request)).get("reason", "generic"))
        else:
            await bot.cancel(challenge_id)
        return web.json_response({"ok": True})

    async def game_action(request):
        game_id, action = request.match_info["id"], request.match_info["action"]
        if game_id not in bot.games:
            raise ValueError("no such game in progress")
        await (bot.resign(game_id) if action == "resign" else bot.abort(game_id))
        log.info("game %s: %s from the dashboard", game_id, action)
        return web.json_response({"ok": True})

    app = web.Application(middlewares=[guard])
    app.add_routes([
        web.get("/", page),
        web.get("/api/state", state),
        web.post("/api/settings", settings),
        web.post("/api/challenge", challenge),
        web.get("/api/bots", bots),
        web.post("/api/bots/challenge", challenge_bots),
        web.post(r"/api/challenge/{id:\w+}/{action:accept|decline|cancel}", challenge_action),
        web.post(r"/api/game/{id:\w+}/{action:resign|abort}", game_action),
    ])
    return app
