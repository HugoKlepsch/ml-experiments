import asyncio
import json
import logging
import random
import tempfile
import time
import unittest
from pathlib import Path

import torch
from aiohttp.test_utils import TestClient, TestServer

from chess_policy_value.lichess_bot.bot import (Bot, Settings, bot_summary, challenge_verdict, pick_opponent, summarize,
                                                updated_settings)
from chess_policy_value.lichess_bot.dashboard import host_allowed, make_app
from chess_policy_value.lichess_bot.engine import ModelCache
from chess_policy_value.lichess_bot.lichess import Lichess, speed_of
from chess_policy_value.lichess_bot.tests.fake_lichess import FakeLichess
from chess_policy_value.model import ChessNet, save_model

logging.getLogger("chess_policy_value").setLevel(logging.WARNING)


def challenge(**over) -> dict:
    ch = {"id": "c1", "variant": {"key": "standard"}, "speed": "blitz", "rated": False,
          "challenger": {"id": "friend", "name": "Friend", "title": "BOT"}, "timeControl": {"type": "clock"}}
    ch.update(over)
    return ch


class VerdictTest(unittest.TestCase):
    def test_accepts_by_default(self):
        self.assertIsNone(challenge_verdict(challenge(), Settings(), busy=0))

    def test_reasons(self):
        s = Settings(speeds=["blitz", "rapid"], allow_rated=False, allow_humans=False, max_games=1)
        self.assertEqual(challenge_verdict(challenge(variant={"key": "chess960"}), s, 0), "standard")
        self.assertEqual(challenge_verdict(challenge(speed="bullet"), s, 0), "tooFast")
        self.assertEqual(challenge_verdict(challenge(speed="classical"), s, 0), "tooSlow")
        self.assertEqual(challenge_verdict(challenge(rated=True), s, 0), "casual")
        self.assertEqual(challenge_verdict(challenge(challenger={"id": "h", "name": "H"}), s, 0), "onlyBot")
        self.assertEqual(challenge_verdict(challenge(), s, busy=1), "later")
        self.assertEqual(challenge_verdict(challenge(), Settings(accept_challenges=False), 0), "later")

    def test_allow_list(self):
        s = Settings(allowed_users=["Friend"])
        self.assertIsNone(challenge_verdict(challenge(), s, 0))
        self.assertEqual(challenge_verdict(challenge(challenger={"id": "other", "name": "Other", "title": "BOT"}), s, 0),
                         "generic")


class SettingsTest(unittest.TestCase):
    def test_patch(self):
        s = updated_settings(Settings(), {"play": {"mode": "search", "max_seconds": 5}, "max_games": 3,
                                          "allowed_users": [" a ", ""], "model": "run/model-1.0M.pt"},
                             {"run/model-1.0M.pt"})
        self.assertEqual((s.play.mode, s.play.max_seconds, s.max_games, s.allowed_users, s.model),
                         ("search", 5.0, 3, ["a"], "run/model-1.0M.pt"))

    def test_rejects(self):
        for patch in [{"play": {"mode": "mcts"}}, {"max_games": 0}, {"max_games": 1.5}, {"max_games": True},
                      {"speeds": ["blitz", "hyper"]}, {"model": "nope.pt"}, {"colour": "white"},
                      {"accept_challenges": "yes"}, {"greeting": "x" * 141}, {"play": {"depth": 3}}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                updated_settings(Settings(), patch, set())

    def test_compute(self):
        self.assertEqual(updated_settings(Settings(), {"threads": 2}, set()).threads, 2)
        for patch in [{"threads": 0}, {"device": "tpu"}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                updated_settings(Settings(), patch, set())
        if torch.cuda.is_available():
            self.assertEqual(updated_settings(Settings(), {"device": "cuda"}, set()).device, "cuda")
        else:
            with self.assertRaises(ValueError):
                updated_settings(Settings(), {"device": "cuda"}, set())

    def test_saved_settings_survive_one_bad_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "settings.json").write_text(json.dumps({"max_games": 99, "greeting": "glhf", "gone": 1}))
            bot = Bot(None, ModelCache(state), state)
            self.assertEqual((bot.settings.max_games, bot.settings.greeting), (Settings().max_games, "glhf"))
            bot.pool.shutdown()


class MatchmakingRulesTest(unittest.TestCase):
    def test_speed_of(self):
        for minutes, inc, speed in [(0.25, 0, "ultraBullet"), (1, 0, "bullet"), (2, 1, "bullet"), (3, 2, "blitz"),
                                    (5, 3, "blitz"), (10, 0, "rapid"), (15, 10, "rapid"), (30, 0, "classical")]:
            self.assertEqual(speed_of(minutes * 60, inc), speed, (minutes, inc))

    def test_settings(self):
        s = updated_settings(Settings(), {"match_enabled": True, "match_minutes": 1, "match_increment": 0}, set())
        self.assertEqual((s.match_enabled, s.match_minutes), (True, 1.0))
        for patch in [{"match_minutes": 0.6}, {"match_minutes": 0.25, "match_increment": 0},
                      {"match_rating_range": -1}, {"match_increment": 61}, {"match_gap_minutes": 0.5}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                updated_settings(Settings(), patch, set())

    def test_pick_opponent(self):
        bots = [bot_summary(FakeLichess.online_bot(name, **ratings)) for name, ratings in [
            ("Near", {"blitz": 1600}), ("Far", {"blitz": 2400}), ("BulletOnly", {"bullet": 1500}), ("Cool", {"blitz": 1450})]]
        rng = random.Random(0)
        picks = {pick_opponent(bots, "blitz", 1500, 300, {"cool"}, rng)["id"] for _ in range(20)}
        self.assertEqual(picks, {"near"})
        picks = {pick_opponent(bots, "blitz", 1500, 0, set(), rng)["id"] for _ in range(40)}
        self.assertEqual(picks, {"near", "far", "cool"})  # any rating, but only bots that play blitz
        self.assertIsNone(pick_opponent(bots, "rapid", 1500, 0, set(), rng))


class OurRatingTest(unittest.TestCase):
    def test_placeholder_ratings_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot = Bot(None, ModelCache(Path(tmp)), Path(tmp))
            bot.pool.shutdown()
            fresh = {"games": 0, "rating": 3000, "rd": 500, "prov": True}
            bot.account = {"perfs": {"bullet": fresh, "blitz": dict(fresh)}}
            self.assertEqual(bot.our_rating("blitz"), 1500)
            bot.account["perfs"]["blitz"] = {"games": 12, "rating": 1830, "prov": True}
            bot.account["perfs"]["rapid"] = {"games": 2, "rating": 1700, "prov": True}
            self.assertEqual((bot.our_rating("blitz"), bot.our_rating("bullet"), bot.our_rating("rapid")),
                             (1830, 1830, 1700))


class SummaryTest(unittest.TestCase):
    def test_counts(self):
        def rec(score, name="Friend", model="m1"):
            return {"score": score, "opponent": {"name": name}, "model": model, "play": {"mode": "policy"},
                    "speed": "blitz"}
        stats = summarize([rec(1), rec(0.5), rec(0), rec(1, "Other"), rec(None)])
        self.assertEqual(stats["totals"], {"games": 4, "wins": 2, "draws": 1, "losses": 1, "score": 0.625,
                                           "aborted": 1})
        self.assertEqual(stats["by_opponent"][0]["key"], "Friend")
        self.assertEqual(stats["by_opponent"][0]["games"], 3)


def test_runs(tmp: Path) -> Path:
    runs = tmp / "runs"
    (runs / "run1").mkdir(parents=True)
    save_model(ChessNet(blocks=1, channels=8), runs / "run1" / "model-00001.0M.pt")
    return runs


async def until(condition, timeout: float = 10.0, what: str = "condition"):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0.02)


class BotTest(unittest.IsolatedAsyncioTestCase):
    async def start(self, fake: FakeLichess, **settings):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tmp = Path(self.tmp.name)
        self.server = TestServer(fake.app())
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.lichess = Lichess("token", str(self.server.make_url("")))
        await self.lichess.__aenter__()
        self.addAsyncCleanup(self.lichess.__aexit__, None, None, None)
        self.bot = Bot(self.lichess, ModelCache(test_runs(tmp)), tmp / "state")
        settings = {"play": {"mode": "policy"}, **settings}  # instant moves keep the games short
        self.bot.settings = updated_settings(self.bot.settings, settings, set())
        self.task = asyncio.create_task(self.bot.run())

        async def stop():
            self.task.cancel()
            for g in list(self.bot.games.values()):
                g.task.cancel()
            await asyncio.gather(self.task, *(g.task for g in self.bot.games.values()), return_exceptions=True)
            self.bot.pool.shutdown()
        self.addAsyncCleanup(stop)
        await until(lambda: self.bot.status == "online", what="online")  # before any event arrives

    async def test_accepts_plays_and_records_a_game(self):
        fake = FakeLichess(resign_after=6)  # resigns at its first turn with 6+ plies on the board
        await self.start(fake, greeting="good luck")
        cid = fake.challenge("Friend", color="black")  # the friend plays black, so we move first
        await until(lambda: len(self.bot.records) == 1, what="the game to finish")
        record = self.bot.records[0]
        self.assertEqual(record["id"], cid)
        self.assertEqual((record["color"], record["score"], record["status"], record["plies"]), ("white", 1.0, "resign", 7))
        self.assertEqual(record["opponent"]["name"], "Friend")
        self.assertEqual(record["model"], "run1/model-00001.0M.pt")
        self.assertEqual(record["rating_diff"], 7)
        self.assertEqual(len(record["evals"]), 4)
        self.assertEqual([m for g, m, _ in fake.moves_posted], record["moves"][0::2])
        self.assertEqual(fake.chats, [(cid, "good luck")])
        self.assertEqual(record["devices"], {"cpu": 4})
        saved = [json.loads(line) for line in (Path(self.tmp.name) / "state" / "games.jsonl").read_text().splitlines()]
        self.assertEqual(saved[0]["id"], cid)
        await until(lambda: not self.bot.games, what="the game to be dropped")  # after the account refresh

    async def test_plays_black_with_search(self):
        fake = FakeLichess(resign_after=5)
        await self.start(fake, play={"mode": "search", "max_seconds": 0.2, "max_nodes": 50})
        fake.challenge("Friend", color="white")
        await until(lambda: len(self.bot.records) == 1, what="the game to finish")
        record = self.bot.records[0]
        self.assertEqual((record["color"], record["score"], record["plies"]), ("black", 1.0, 6))
        self.assertGreater(record["mean_nodes"], 1)

    async def test_aborts_a_game_the_opponent_never_starts(self):
        fake = FakeLichess()
        fake.opponent_moves = False
        await self.start(fake)
        self.bot.no_start_after, self.bot.chore_every = 0.5, 0.05
        for n, their_color in enumerate(["white", "black"], 1):  # they never move first, or never answer ours
            started = time.monotonic()
            fake.challenge("Friend", color=their_color)
            await until(lambda: len(self.bot.records) == n, what="the abort")
            self.assertGreaterEqual(time.monotonic() - started, 0.5)
        self.assertEqual([(r["color"], r["status"], r["plies"], r["score"]) for r in self.bot.records],
                         [("black", "aborted", 0, None), ("white", "aborted", 1, None)])

    async def test_declines_what_the_settings_rule_out(self):
        fake = FakeLichess()
        await self.start(fake)
        cid = fake.challenge("Friend", variant="chess960")
        await until(lambda: cid in fake.declined, what="the decline")
        self.assertEqual(fake.declined[cid], "standard")
        self.assertEqual(self.bot.games, {})

    async def test_manual_mode_waits_for_a_click(self):
        fake = FakeLichess(resign_after=2)
        await self.start(fake, accept_mode="manual")
        cid = fake.challenge("Friend")
        await until(lambda: cid in self.bot.incoming, what="the challenge to wait")
        self.assertIn(cid, fake.challenges)  # not answered yet
        await self.bot.accept(cid)
        await until(lambda: len(self.bot.records) == 1, what="the game to finish")

    async def test_accepts_a_draw_offer_when_losing(self):
        fake = FakeLichess(offer_draw_at=2)  # with its first move
        await self.start(fake, draw_below=1.0)  # every position counts as worse than a draw
        fake.challenge("Friend", color="black")
        await until(lambda: len(self.bot.records) == 1, what="the game to finish")
        self.assertEqual((self.bot.records[0]["status"], self.bot.records[0]["score"]), ("draw", 0.5))
        self.assertTrue(fake.moves_posted[-1][2])

    async def test_ignores_a_draw_offer_otherwise(self):
        fake = FakeLichess(offer_draw_at=2, resign_after=6)
        await self.start(fake, draw_below=0.0)
        fake.challenge("Friend", color="black")
        await until(lambda: len(self.bot.records) == 1, what="the game to finish")
        self.assertEqual(self.bot.records[0]["status"], "resign")
        self.assertFalse(any(offer for _, _, offer in fake.moves_posted))

    async def test_challenges_several_bots_and_withdraws_the_rest_when_full(self):
        fake = FakeLichess(resign_after=4)
        fake.answers = {"acceptor": "accept"}  # the others never answer
        await self.start(fake, max_games=1)
        result = await self.bot.challenge_bots(["Slowpoke", "Acceptor", "Other"], rated=False, color="random",
                                               minutes=3, increment=2, days=None)
        self.assertEqual((len(result["sent"]), result["failed"]), (3, []))
        await until(lambda: self.bot.games, what="the game to start")
        await until(lambda: not self.bot.outgoing, what="the other challenges to be withdrawn")
        self.assertEqual(sorted(fake.cancelled), sorted(set(result["sent"]) - set(self.bot.games)))
        with self.assertRaises(ValueError):  # full: no more until the game ends
            await self.bot.challenge_bots(["Other"], rated=False, color="random", minutes=3, increment=2, days=None)
        await until(lambda: len(self.bot.records) == 1, what="the game to finish")
        self.assertEqual(self.bot.records[0]["opponent"]["name"], "Acceptor")
        self.assertEqual(self.bot.bots_view()["bots"], [])  # not fetched yet

    async def test_declines_and_lapses_are_remembered(self):
        fake = FakeLichess()
        fake.answers = {"decliner": "decline"}
        await self.start(fake)
        self.bot.challenge_lifetime, self.bot.chore_every = 0.3, 0.05
        for name in ["Decliner", "Sleepy"]:
            await self.bot.challenge(name, rated=False, color="random", minutes=3, increment=2, days=None)
        await until(lambda: len(self.bot.answers) == 2 and not self.bot.outgoing, what="both answers")
        self.assertEqual((self.bot.answers["decliner"]["answer"], self.bot.answers["decliner"]["reason"]),
                         ("declined", "later"))
        self.assertEqual(self.bot.answers["sleepy"]["answer"], "no answer")
        self.assertEqual(self.bot.games, {})

    async def test_matchmaking_challenges_a_suitable_bot_when_idle(self):
        fake = FakeLichess(resign_after=4)
        fake.online = [FakeLichess.online_bot("Testbot", blitz=1500),  # ourselves
                       FakeLichess.online_bot("Far", blitz=2600), FakeLichess.online_bot("BulletOnly", bullet=1500),
                       FakeLichess.online_bot("Near", blitz=1650)]
        fake.answers = {"near": "accept", "far": "accept", "bulletonly": "accept"}
        await self.start(fake)
        self.bot.chore_every = 0.05
        self.assertEqual(self.bot.match_note, "off")
        self.bot.update_settings({"match_enabled": True, "match_idle_minutes": 0, "match_minutes": 3,
                                  "match_increment": 2, "match_rating_range": 300})
        await until(lambda: len(self.bot.records) == 1, what="a matchmade game to finish")
        self.assertEqual(self.bot.records[0]["opponent"]["name"], "Near")
        self.assertEqual([name for name, _ in fake.created], ["Near"])
        self.assertEqual((fake.created[0][1]["clock.limit"], fake.created[0][1]["rated"]), ("180", "false"))

    async def test_matchmaking_waits_the_gap_whatever_the_answer(self):
        fake = FakeLichess()
        fake.online = [FakeLichess.online_bot("Grumpy", blitz=1500), FakeLichess.online_bot("Sulky", blitz=1500)]
        fake.answers = {"grumpy": "decline", "sulky": "decline"}
        await self.start(fake)
        self.bot.chore_every = 0.05
        self.bot.update_settings({"match_enabled": True, "match_idle_minutes": 0, "match_gap_minutes": 5,
                                  "match_minutes": 3, "match_increment": 2})
        await until(lambda: self.bot.answers, what="a decline")
        await asyncio.sleep(0.5)  # ten chores: without the gap, the other bot would have been challenged by now
        self.assertEqual(len(fake.created), 1)
        self.assertEqual(self.bot.match_note, "next challenge in 5 min")

    async def test_what_lichess_says_when_rate_limiting_is_kept(self):
        fake = FakeLichess()
        fake.online = [FakeLichess.online_bot("Busy", blitz=1500)]
        fake.limit_challenges = json.dumps({"error": "Too many challenges today"})
        await self.start(fake)
        result = await self.bot.challenge_bots(["Busy", "Other"], rated=False, color="random", minutes=3, increment=2,
                                               days=None)
        self.assertEqual([f["error"] for f in result["failed"]], 2 * [
            "Lichess is rate-limiting challenges (Too many challenges today (Retry-After: 60)); try later"])
        self.bot.chore_every = 0.05
        with self.assertLogs("chess_policy_value.lichess_bot.bot", "WARNING") as logs:
            self.bot.update_settings({"match_enabled": True, "match_idle_minutes": 0, "match_minutes": 3,
                                      "match_increment": 2})
            await until(lambda: self.bot.match_note.startswith("Lichess is limiting"), what="matchmaking to back off")
        said = "(Too many challenges today (Retry-After: 60)); pausing 10 min"
        self.assertTrue(any(said in line for line in logs.output), logs.output)
        self.assertTrue(self.bot.match_note.startswith(
            "Lichess is limiting challenges (Too many challenges today (Retry-After: 60)); trying again in"))

    async def test_dashboard(self):
        fake = FakeLichess()
        await self.start(fake)
        client = TestClient(TestServer(make_app(self.bot)))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        local = {"Host": "127.0.0.1"}

        resp = await client.get("/", headers=local)
        self.assertEqual(resp.status, 200)
        self.assertIn("<title>", await resp.text())

        state = await (await client.get("/api/state", headers=local)).json()
        self.assertEqual(state["bot"]["username"], "Testbot")
        self.assertEqual([c["id"] for c in state["checkpoints"]], ["run1/model-00001.0M.pt"])
        self.assertEqual(state["bot"]["devices"][0]["id"], "cpu")

        resp = await client.post("/api/settings", json={"threads": 2}, headers=local)  # takes effect mid-game too
        self.assertEqual((resp.status, self.bot.settings.threads), (200, 2))

        resp = await client.post("/api/settings", json={"play": {"mode": "search"}, "max_games": 1}, headers=local)
        self.assertEqual(resp.status, 200)
        self.assertEqual((self.bot.settings.play.mode, self.bot.settings.max_games), ("search", 1))
        saved = json.loads((Path(self.tmp.name) / "state" / "settings.json").read_text())
        self.assertEqual(saved["play"]["mode"], "search")

        resp = await client.post("/api/settings", json={"max_games": 99}, headers=local)
        self.assertEqual(resp.status, 400)

        resp = await client.post("/api/challenge", json={"username": "friend", "minutes": 3, "increment": 2,
                                                         "rated": False, "color": "white"}, headers=local)
        self.assertEqual(resp.status, 200, await resp.text())
        await until(lambda: self.bot.outgoing, what="the outgoing challenge")
        cid = next(iter(self.bot.outgoing))
        resp = await client.post(f"/api/challenge/{cid}/cancel", json={}, headers=local)
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.bot.outgoing, {})

        resp = await client.post("/api/challenge", json={"username": "friend", "minutes": 0.6, "increment": 2},
                                 headers=local)
        self.assertEqual(resp.status, 400)

        fake.online = [FakeLichess.online_bot("Testbot", blitz=1500), FakeLichess.online_bot("Maia1", blitz=1354)]
        view = await (await client.get("/api/bots", headers=local)).json()
        self.assertEqual([b["username"] for b in view["bots"]], ["Maia1"])  # not ourselves
        self.assertEqual((view["bots"][0]["perfs"]["blitz"]["rating"], view["ours"]["blitz"]), (1354, 1500))
        terms = {"minutes": 3, "increment": 2, "rated": False, "color": "random"}
        for usernames in [[], ["x!"], [f"bot{i}" for i in range(21)], "Maia1"]:
            resp = await client.post("/api/bots/challenge", json={"usernames": usernames, **terms}, headers=local)
            self.assertEqual(resp.status, 400, usernames)
        resp = await client.post("/api/bots/challenge", json={"usernames": ["Maia1", "Maia1"], **terms}, headers=local)
        self.assertEqual(resp.status, 200, await resp.text())
        self.assertEqual(len((await resp.json())["sent"]), 1)  # duplicates dropped
        state = await (await client.get("/api/state", headers=local)).json()
        self.assertEqual((state["match"]["speed"], state["answers"]), ("blitz", {}))

        # Refused: a name that isn't ours (DNS rebinding), a form post, another origin.
        self.assertEqual((await client.get("/api/state", headers={"Host": "evil.example"})).status, 403)
        resp = await client.post("/api/settings", data="max_games=1",
                                 headers={**local, "Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(resp.status, 415)
        resp = await client.post("/api/settings", json={"max_games": 2},
                                 headers={**local, "Origin": "http://evil.example"})
        self.assertEqual(resp.status, 403)


class HostTest(unittest.TestCase):
    def test_hosts(self):
        for host in ["localhost:8765", "127.0.0.1:8765", "[::1]:8765", "192.0.2.7:8765", "localhost"]:
            self.assertTrue(host_allowed(host, set()), host)
        self.assertFalse(host_allowed("evil.example:8765", set()))
        self.assertTrue(host_allowed("mybox:8765", {"mybox"}))


if __name__ == "__main__":
    unittest.main()
