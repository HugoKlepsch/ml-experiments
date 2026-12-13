"""The parts of the Lichess Bot API the bot uses, over aiohttp.

Two kinds of call: ordinary requests (accept a challenge, play a move), which
the API asks us to make one at a time, and long-lived ND-JSON streams (incoming
events, one per game), which stay open and yield one dict per line. Lichess
sends an empty line every few seconds to keep a stream alive; those are skipped.

API reference: https://lichess.org/api (tags Bot, Board and Challenges).
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator

import aiohttp

log = logging.getLogger(__name__)

USER_AGENT = "chess_policy_value-lichess-bot/1"

# What Lichess allows when creating a challenge.
CLOCK_LIMITS = {0, 15, 30, 45, 60, 90} | {60 * m for m in range(1, 181)}  # initial time, seconds
DAYS = {1, 2, 3, 5, 7, 10, 14}  # correspondence: days per move
CHALLENGE_LIFETIME = 20  # seconds an unanswered real-time challenge lasts before Lichess withdraws it


def speed_of(limit: float, increment: float) -> str:
    """Lichess's speed category for a clock: by limit + 40 × increment, in seconds."""
    estimate = limit + 40 * increment
    for speed, below in (("ultraBullet", 30), ("bullet", 180), ("blitz", 480), ("rapid", 1500)):
        if estimate < below:
            return speed
    return "classical"


class LichessError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message


class RateLimited(LichessError):
    """HTTP 429. Lichess asks for a full minute's wait before trying again.

    The message is what Lichess said, plus its Retry-After header if it sent one.
    """


def _error_message(body: str) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return body.strip()[:200]
    if isinstance(data, dict) and "error" in data:
        error = data["error"]
        return error if isinstance(error, str) else json.dumps(error)
    return body.strip()[:200]


def _rate_limited(resp: aiohttp.ClientResponse, body: str) -> RateLimited:
    message = _error_message(body) or "no reason given"
    if resp.headers.get("Retry-After"):
        message += f" (Retry-After: {resp.headers['Retry-After']})"
    return RateLimited(429, message)


class Lichess:
    def __init__(self, token: str, base_url: str = "https://lichess.org"):
        self.base_url = base_url.rstrip("/")
        self._token = token
        self._session: aiohttp.ClientSession | None = None
        self._one_at_a_time = asyncio.Lock()
        self.user_agent = USER_AGENT

    async def __aenter__(self):
        self._session = aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {self._token}"},
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
        )
        return self

    async def __aexit__(self, *exc):
        await self._session.close()

    def identify(self, username: str) -> None:
        """Name the bot account in the User-Agent, as Lichess asks API clients to."""
        self.user_agent = f"{USER_AGENT} user:{username}"

    async def _request(self, method: str, path: str, *, data=None, params=None, timeout: float = 20) -> dict:
        async with self._one_at_a_time:
            async with self._session.request(
                method, self.base_url + path, data=data, params=params,
                headers={"User-Agent": self.user_agent}, timeout=aiohttp.ClientTimeout(total=timeout),
            ) as resp:
                body = await resp.text()
                if resp.status == 429:
                    raise _rate_limited(resp, body)
                if resp.status >= 400:
                    raise LichessError(resp.status, _error_message(body))
                return json.loads(body) if body.strip() else {}

    async def stream(self, path: str, read_timeout: float = 60, on_open=None) -> AsyncIterator[dict]:
        """Yield each JSON line of an ND-JSON stream until the server closes it.

        `on_open` is called once the server has accepted the stream. A silent
        stream (no keep-alive for `read_timeout` seconds) raises
        asyncio.TimeoutError, so the caller can reconnect.
        """
        async with self._session.get(
            self.base_url + path, headers={"User-Agent": self.user_agent},
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=15, sock_read=read_timeout),
        ) as resp:
            if resp.status == 429:
                raise _rate_limited(resp, await resp.text())
            if resp.status >= 400:
                raise LichessError(resp.status, _error_message(await resp.text()))
            if on_open:
                on_open()
            async for raw in resp.content:
                line = raw.strip()
                if line:
                    yield json.loads(line)

    # Account

    async def account(self) -> dict:
        return await self._request("GET", "/api/account")

    async def upgrade_to_bot(self) -> dict:
        """Irreversible: the account becomes a BOT account and can only play as one."""
        return await self._request("POST", "/api/bot/account/upgrade")

    async def online_bots(self, nb: int = 512) -> list[dict]:
        """The BOT accounts connected right now (at most 512), with their ratings."""
        return [user async for user in self.stream(f"/api/bot/online?nb={nb}", read_timeout=30)]

    # Event and game streams

    def events(self, on_open=None) -> AsyncIterator[dict]:
        """Challenges and game starts/finishes. Opening it replays current challenges and games."""
        return self.stream("/api/stream/event", on_open=on_open)

    def game(self, game_id: str) -> AsyncIterator[dict]:
        """gameFull first, then gameState after every move, plus chatLine and opponentGone."""
        return self.stream(f"/api/bot/game/stream/{game_id}")

    # Playing

    async def move(self, game_id: str, uci: str, offering_draw: bool = False) -> dict:
        params = {"offeringDraw": "true"} if offering_draw else None
        return await self._request("POST", f"/api/bot/game/{game_id}/move/{uci}", params=params)

    async def draw(self, game_id: str, accept: bool) -> dict:
        return await self._request("POST", f"/api/bot/game/{game_id}/draw/{'yes' if accept else 'no'}")

    async def resign(self, game_id: str) -> dict:
        return await self._request("POST", f"/api/bot/game/{game_id}/resign")

    async def abort(self, game_id: str) -> dict:
        return await self._request("POST", f"/api/bot/game/{game_id}/abort")

    async def claim_victory(self, game_id: str) -> dict:
        return await self._request("POST", f"/api/bot/game/{game_id}/claim-victory")

    async def chat(self, game_id: str, text: str, room: str = "player") -> dict:
        return await self._request("POST", f"/api/bot/game/{game_id}/chat", data={"room": room, "text": text})

    # Challenges

    async def accept_challenge(self, challenge_id: str) -> dict:
        return await self._request("POST", f"/api/challenge/{challenge_id}/accept")

    async def decline_challenge(self, challenge_id: str, reason: str = "generic") -> dict:
        return await self._request("POST", f"/api/challenge/{challenge_id}/decline", data={"reason": reason})

    async def cancel_challenge(self, challenge_id: str) -> dict:
        return await self._request("POST", f"/api/challenge/{challenge_id}/cancel")

    async def create_challenge(self, username: str, *, rated: bool, color: str = "random",
                               clock_limit: int | None = None, clock_increment: int | None = None,
                               days: int | None = None) -> dict:
        """Challenge `username` to a standard game: a clock in seconds, or days per move.

        Unanswered, a real-time challenge lasts CHALLENGE_LIFETIME seconds.
        """
        data = {"rated": "true" if rated else "false", "color": color, "variant": "standard"}
        if days is not None:
            data["days"] = str(days)
        else:
            data["clock.limit"] = str(clock_limit)
            data["clock.increment"] = str(clock_increment)
        answer = await self._request("POST", f"/api/challenge/{username}", data=data)
        # The reference says the challenge comes back bare; some clients read it from a "challenge" key.
        return answer["challenge"] if isinstance(answer.get("challenge"), dict) else answer
