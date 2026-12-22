"""Enough of Lichess to test the bot against: one BOT account, challenges, and games
against an opponent who plays random legal moves. Other bots can be "online"
(`online`), and answer our challenges as `answers` says: accept, decline, or
(by default) not at all.

Tests start it in-process. It also runs on its own, to try the dashboard without
a real account (the token can be anything):

    python -m chess_policy_value.lichess_bot.tests.fake_lichess --port 9999 &
    LICHESS_BOT_TOKEN=x python -m chess_policy_value.lichess_bot --lichess-url http://127.0.0.1:9999

It sends a challenge from "friend" every so often (--challenge-every seconds),
and lists 40 made-up online bots that answer challenges at random.
"""

import argparse
import asyncio
import itertools
import json
import random

import chess
from aiohttp import web

_ids = (f"g{n:07d}" for n in itertools.count(1))


class FakeGame:
    def __init__(self, game_id: str, bot_color: str, opponent: dict, clock: dict | None, rated: bool, speed: str):
        self.id = game_id
        self.bot_color = bot_color
        self.opponent = opponent
        self.clock = clock  # initial, increment in ms
        self.rated = rated
        self.speed = speed
        self.board = chess.Board()
        self.status = "started"
        self.winner = None
        self.draw_offer = None  # "white" or "black": who is offering
        self.listeners: list[asyncio.Queue] = []
        self.times = {"wtime": clock["initial"], "btime": clock["initial"]} if clock else {"wtime": 2**31 - 1, "btime": 2**31 - 1}

    def state(self) -> dict:
        s = {"type": "gameState", "moves": " ".join(m.uci() for m in self.board.move_stack),
             **self.times, "winc": (self.clock or {}).get("increment", 0), "binc": (self.clock or {}).get("increment", 0),
             "status": self.status}
        if self.winner:
            s["winner"] = self.winner
        if self.draw_offer:
            s["wdraw" if self.draw_offer == "white" else "bdraw"] = True
        return s

    def full(self, bot: dict) -> dict:
        me = {"id": bot["id"], "name": bot["username"], "title": "BOT", "rating": 1500}
        them = {"id": self.opponent["id"], "name": self.opponent["name"], "title": self.opponent.get("title"),
                "rating": self.opponent.get("rating", 1500)}
        white, black = (me, them) if self.bot_color == "white" else (them, me)
        full = {"type": "gameFull", "id": self.id, "variant": {"key": "standard", "name": "Standard"},
                "speed": self.speed, "perf": {"name": self.speed}, "rated": self.rated, "createdAt": 0,
                "white": white, "black": black, "initialFen": "startpos", "state": self.state()}
        if self.clock:
            full["clock"] = self.clock
        return full

    def broadcast(self) -> None:
        for q in self.listeners:
            q.put_nowait(self.state())


class FakeLichess:
    def __init__(self, bot_id: str = "testbot", resign_after: int | None = None, seed: int = 0,
                 offer_draw_at: int | None = None):
        self.bot = {"id": bot_id, "username": bot_id.capitalize(), "title": "BOT",
                    "url": f"https://lichess.org/@/{bot_id}",
                    "perfs": {"blitz": {"games": 3, "rating": 1500, "prov": True}}}
        self.resign_after = resign_after  # the opponent resigns once this many plies are on the board
        self.offer_draw_at = offer_draw_at  # the opponent offers a draw with its move at this ply
        self.rng = random.Random(seed)
        self.events: asyncio.Queue = asyncio.Queue()
        self.challenges: dict[str, dict] = {}
        self.games: dict[str, FakeGame] = {}
        self.declined: dict[str, str] = {}
        self.moves_posted: list[tuple[str, str, bool]] = []
        self.chats: list[tuple[str, str]] = []
        self.draw_answers: list[tuple[str, bool]] = []
        self.online: list[dict] = []  # what /api/bot/online lists
        self.answers: dict[str, str] = {}  # user id -> "accept" or "decline" our challenges; others ignore them
        self.created: list[tuple[str, dict]] = []  # (username, form) for each challenge we sent
        self.cancelled: list[str] = []
        self.limit_challenges: str | None = None  # a body to answer every challenge with, as HTTP 429
        self.opponent_moves = True  # False: the opponent never moves, like a bot that hung after accepting

    @staticmethod
    def online_bot(name: str, **ratings: int) -> dict:
        """An entry for `online`: online_bot("maia1", blitz=1354, bullet=1687)."""
        return {"id": name.lower(), "username": name, "title": "BOT",
                "perfs": {speed: {"games": 100, "rating": r, "rd": 45, "prog": 0} for speed, r in ratings.items()}}

    # Driving it from a test

    def challenge(self, challenger: str = "friend", *, variant: str = "standard", speed: str = "blitz",
                  rated: bool = False, color: str = "random", title: str | None = "BOT",
                  limit: int = 180, increment: int = 2) -> str:
        cid = next(_ids)
        final = color if color != "random" else self.rng.choice(["white", "black"])
        tc = ({"type": "clock", "limit": limit, "increment": increment, "show": f"{limit // 60}+{increment}"}
              if speed != "correspondence" else {"type": "correspondence", "daysPerTurn": 1})
        ch = {"id": cid, "url": f"https://lichess.org/{cid}", "status": "created",
              "challenger": {"id": challenger.lower(), "name": challenger, "rating": 1600, "title": title},
              "destUser": {"id": self.bot["id"], "name": self.bot["username"], "rating": 1500, "title": "BOT"},
              "variant": {"key": variant, "name": variant}, "rated": rated, "speed": speed, "timeControl": tc,
              "color": color, "finalColor": final, "perf": {"icon": "", "name": speed}}
        self.challenges[cid] = ch
        self.events.put_nowait({"type": "challenge", "challenge": ch})
        return cid

    def _start(self, ch: dict, bot_color: str, opponent: dict) -> FakeGame:
        tc = ch["timeControl"]
        clock = {"initial": tc["limit"] * 1000, "increment": tc["increment"] * 1000} if tc["type"] == "clock" else None
        game = FakeGame(ch["id"], bot_color, opponent, clock, ch["rated"], ch["speed"])
        self.games[game.id] = game
        self.events.put_nowait({"type": "gameStart", "game": {
            "gameId": game.id, "fullId": game.id + "abcd", "id": game.id, "color": bot_color,
            "opponent": {"id": opponent["id"], "username": opponent["name"], "rating": opponent.get("rating", 1500)},
            "speed": ch["speed"], "rated": ch["rated"], "isMyTurn": bot_color == "white"}})
        if bot_color == "black":
            asyncio.get_running_loop().call_later(0.05, self._opponent_move, game)
        return game

    def _end(self, game: FakeGame, status: str, winner: str | None) -> None:
        game.status, game.winner = status, winner
        game.broadcast()
        info = {"gameId": game.id, "id": game.id, "color": game.bot_color, "status": {"name": status},
                "opponent": {"id": game.opponent["id"], "username": game.opponent["name"], "rating": 1600}}
        if winner:
            info["winner"] = winner
        if status not in ("aborted", "noStart"):
            info["ratingDiff"] = 7 if winner == game.bot_color else -7 if winner else 0
        self.events.put_nowait({"type": "gameFinish", "game": info})

    def _check_over(self, game: FakeGame) -> bool:
        outcome = game.board.outcome(claim_draw=False)
        if outcome is None:
            return False
        if outcome.winner is not None:
            self._end(game, "mate", "white" if outcome.winner else "black")
        else:
            self._end(game, "stalemate" if outcome.termination == chess.Termination.STALEMATE else "draw", None)
        return True

    def _opponent_move(self, game: FakeGame) -> None:
        if game.status != "started" or not self.opponent_moves:
            return
        their = "black" if game.bot_color == "white" else "white"
        if self.resign_after is not None and len(game.board.move_stack) >= self.resign_after:
            self._end(game, "resign", game.bot_color)
            return
        game.board.push(self.rng.choice(list(game.board.legal_moves)))
        game.draw_offer = their if self.offer_draw_at == len(game.board.move_stack) else None
        if not self._check_over(game):
            game.broadcast()

    # The API

    def app(self) -> web.Application:
        app = web.Application()
        app.add_routes([
            web.get("/api/account", self.h_account),
            web.post("/api/bot/account/upgrade", self.h_ok),
            web.get("/api/bot/online", self.h_online),
            web.get("/api/stream/event", self.h_events),
            web.get("/api/bot/game/stream/{id}", self.h_game_stream),
            web.post("/api/bot/game/{id}/move/{move}", self.h_move),
            web.post("/api/bot/game/{id}/resign", self.h_resign),
            web.post("/api/bot/game/{id}/abort", self.h_abort),
            web.post("/api/bot/game/{id}/draw/{answer}", self.h_draw),
            web.post("/api/bot/game/{id}/chat", self.h_chat),
            web.post("/api/challenge/{id}/accept", self.h_accept),
            web.post("/api/challenge/{id}/decline", self.h_decline),
            web.post("/api/challenge/{id}/cancel", self.h_cancel),
            web.post("/api/challenge/{username}", self.h_create),
        ])
        return app

    async def _ndjson(self, request, queue: asyncio.Queue, first: list[dict]) -> web.StreamResponse:
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)
        for item in first:
            await resp.write((json.dumps(item) + "\n").encode())
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), 1.0)
            except asyncio.TimeoutError:
                await resp.write(b"\n")  # keep-alive, as Lichess sends
                continue
            await resp.write((json.dumps(item) + "\n").encode())
            if item.get("type") == "gameState" and item["status"] not in ("created", "started"):
                break
        return resp

    async def h_account(self, request):
        return web.json_response(self.bot)

    async def h_ok(self, request):
        return web.json_response({"ok": True})

    async def h_online(self, request):
        nb = int(request.query.get("nb", 100))
        body = "".join(json.dumps(u) + "\n" for u in self.online[:nb])
        return web.Response(text=body, content_type="application/x-ndjson")

    async def h_events(self, request):
        return await self._ndjson(request, self.events, [])

    async def h_game_stream(self, request):
        game = self.games.get(request.match_info["id"])
        if game is None:
            return web.json_response({"error": "Not found"}, status=404)
        queue: asyncio.Queue = asyncio.Queue()
        game.listeners.append(queue)
        if game.status != "started":
            queue.put_nowait(game.state())
        try:
            return await self._ndjson(request, queue, [game.full(self.bot)])
        finally:
            game.listeners.remove(queue)

    async def h_move(self, request):
        game = self.games.get(request.match_info["id"])
        if game is None or game.status != "started":
            return web.json_response({"error": "Not your turn, or game already over"}, status=400)
        if ("white" if game.board.turn else "black") != game.bot_color:
            return web.json_response({"error": "Not your turn, or game already over"}, status=400)
        try:
            move = game.board.parse_uci(request.match_info["move"])
        except ValueError:
            return web.json_response({"error": "Illegal move"}, status=400)
        offering = request.query.get("offeringDraw") == "true"
        self.moves_posted.append((game.id, move.uci(), offering))
        game.board.push(move)
        if offering and game.draw_offer and game.draw_offer != game.bot_color:
            self._end(game, "draw", None)
            return web.json_response({"ok": True})
        game.draw_offer = None
        if not self._check_over(game):
            game.broadcast()
            asyncio.get_running_loop().call_later(0.02, self._opponent_move, game)
        return web.json_response({"ok": True})

    async def h_resign(self, request):
        game = self.games[request.match_info["id"]]
        self._end(game, "resign", "black" if game.bot_color == "white" else "white")
        return web.json_response({"ok": True})

    async def h_abort(self, request):
        game = self.games[request.match_info["id"]]
        if len(game.board.move_stack) >= 2:
            return web.json_response({"error": "This game can no longer be aborted"}, status=400)
        self._end(game, "aborted", None)
        return web.json_response({"ok": True})

    async def h_draw(self, request):
        game = self.games[request.match_info["id"]]
        accept = request.match_info["answer"] == "yes"
        self.draw_answers.append((game.id, accept))
        if accept and game.draw_offer and game.draw_offer != game.bot_color:
            self._end(game, "draw", None)
        return web.json_response({"ok": True})

    async def h_chat(self, request):
        data = await request.post()
        self.chats.append((request.match_info["id"], data["text"]))
        return web.json_response({"ok": True})

    async def h_accept(self, request):
        ch = self.challenges.pop(request.match_info["id"], None)
        if ch is None:
            return web.json_response({"error": "Not found"}, status=404)
        bot_color = "black" if ch["finalColor"] == "white" else "white"  # finalColor is the challenger's
        self._start(ch, bot_color, {"id": ch["challenger"]["id"], "name": ch["challenger"]["name"],
                                    "title": ch["challenger"].get("title"), "rating": ch["challenger"].get("rating")})
        return web.json_response({"ok": True})

    async def h_decline(self, request):
        data = await request.post()
        cid = request.match_info["id"]
        self.challenges.pop(cid, None)
        self.declined[cid] = data.get("reason", "generic")
        return web.json_response({"ok": True})

    async def h_cancel(self, request):
        self.cancelled.append(request.match_info["id"])
        ch = self.challenges.pop(request.match_info["id"], None)
        if ch:
            self.events.put_nowait({"type": "challengeCanceled", "challenge": ch})
        return web.json_response({"ok": True})

    async def h_create(self, request):
        if self.limit_challenges is not None:
            return web.Response(status=429, text=self.limit_challenges, content_type="application/json",
                                headers={"Retry-After": "60"})
        data = await request.post()
        username = request.match_info["username"]
        cid = next(_ids)
        limit, inc = data.get("clock.limit"), data.get("clock.increment")
        tc = ({"type": "clock", "limit": int(limit), "increment": int(inc), "show": f"{int(limit) // 60}+{inc}"}
              if limit is not None else {"type": "correspondence", "daysPerTurn": int(data.get("days", 1))})
        ch = {"id": cid, "url": f"https://lichess.org/{cid}", "status": "created",
              "challenger": {"id": self.bot["id"], "name": self.bot["username"], "title": "BOT", "rating": 1500},
              "destUser": {"id": username.lower(), "name": username, "rating": 1600, "title": "BOT"},
              "variant": {"key": "standard", "name": "Standard"}, "rated": data.get("rated") == "true",
              "speed": "blitz" if limit is not None else "correspondence", "timeControl": tc,
              "color": data.get("color", "random"), "finalColor": "white", "perf": {"icon": "", "name": "Blitz"},
              "direction": "out"}
        self.challenges[cid] = ch
        self.created.append((username, dict(data)))
        self.events.put_nowait({"type": "challenge", "challenge": ch})
        answer = self.answers.get(username.lower())
        if answer in ("accept", "decline"):
            asyncio.get_running_loop().call_later(0.05, self._answer, cid, answer)
        return web.json_response(ch)

    def _answer(self, cid: str, answer: str) -> None:
        ch = self.challenges.pop(cid, None)
        if ch is None:  # cancelled meanwhile
            return
        if answer == "accept":
            dest = ch["destUser"]
            self._start(ch, ch["finalColor"], {"id": dest["id"], "name": dest["name"], "title": "BOT",
                                               "rating": dest["rating"]})
        else:
            self.events.put_nowait({"type": "challengeDeclined", "challenge": {
                **ch, "status": "declined", "declineReason": "I'm not accepting challenges at the moment.",
                "declineReasonKey": "later"}})


async def _serve(port: int, every: float, resign_after: int | None) -> None:
    fake = FakeLichess(resign_after=resign_after, seed=random.randrange(1 << 30))
    for i in range(40):  # some bots to list and challenge; they answer at random
        name = f"{fake.rng.choice(['Maia', 'Stock', 'Leela', 'Tiny', 'Ultra', 'Deep'])}Bot{i}"
        speeds = fake.rng.sample(["bullet", "blitz", "rapid", "classical"], fake.rng.randint(1, 4))
        fake.online.append(FakeLichess.online_bot(name, **{s: fake.rng.randint(900, 2800) for s in speeds}))
        fake.answers[name.lower()] = fake.rng.choice(["accept", "decline", "ignore"])
    runner = web.AppRunner(fake.app(), access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    print(f"fake Lichess on http://127.0.0.1:{port}/; a challenge from 'friend' every {every:.0f} s", flush=True)
    while True:
        if not any(g.status == "started" for g in fake.games.values()):
            fake.challenge("friend", speed=fake.rng.choice(["blitz", "rapid"]), limit=300, increment=3)
        await asyncio.sleep(every)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=9999)
    p.add_argument("--challenge-every", type=float, default=20.0)
    p.add_argument("--resign-after", type=int, default=None, help="the opponent resigns at this many plies")
    args = p.parse_args()
    try:
        asyncio.run(_serve(args.port, args.challenge_every, args.resign_after))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
