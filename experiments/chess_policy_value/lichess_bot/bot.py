"""The bot itself: answers challenges, plays its games, keeps the record.

One asyncio loop runs everything. The incoming-event stream brings challenges
and game starts; each game gets its own task reading that game's stream and
answering with a move whenever it's our turn. Thinking happens in a thread pool
so the loop keeps serving the dashboard and the other games meanwhile.

Each game is played start to finish with the checkpoint and settings in force
when it began. Changing them in the dashboard affects the next game, so every
game in the record belongs to exactly one configuration.

Lichess has no matchmaking for bots (they can't use the lobby), so games
happen only by challenge. Besides answering challenges, the bot can challenge
bots from the online list on request, and, if matchmaking is switched on,
challenge a random suitable one by itself whenever it has been idle a while,
and no more often than a set number of minutes.

Files, in the state directory (runs/lichess_bot/ by default):
    settings.json   what the dashboard last saved
    games.jsonl     one line per finished game
    bot.log         everything logged
"""

import asyncio
import copy
import dataclasses
import json
import logging
import os
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
import chess
import chess.svg
import numpy as np
import torch

from .engine import ModelCache, Network, PlaySettings, devices, find_checkpoints, move_budget, think
from .lichess import CHALLENGE_LIFETIME, CLOCK_LIMITS, Lichess, LichessError, RateLimited, speed_of

log = logging.getLogger(__name__)

SPEEDS = ["ultraBullet", "bullet", "blitz", "rapid", "classical", "correspondence"]
ONGOING = ("created", "started")
RATED_SPEEDS = ["bullet", "blitz", "rapid", "classical", "correspondence"]  # the ratings a bot can have
DEFAULT_RATING = 1500
# A real-time game whose opponent hasn't made its first move by then is aborted. Lichess normally aborts these
# itself, but once kept one open for 30 hours, and the bot sat busy the whole time.
NO_START_AFTER = 120  # seconds


@dataclass
class Settings:
    model: str = "latest"  # a checkpoint id from find_checkpoints(), or "latest": the newest when the game starts
    play: PlaySettings = field(default_factory=PlaySettings)
    accept_challenges: bool = True
    accept_mode: str = "auto"  # "auto", or "manual": wait for a click in the dashboard
    allowed_users: list[str] = field(default_factory=list)  # empty: anyone
    allow_bots: bool = True
    allow_humans: bool = True
    speeds: list[str] = field(default_factory=lambda: ["bullet", "blitz", "rapid", "classical", "correspondence"])
    allow_rated: bool = True
    allow_casual: bool = True
    max_games: int = 2
    draw_below: float = 0.35  # accept a draw offer, or claim a repetition, when our expected score is below this
    greeting: str = ""  # said in the player chat when a game starts
    device: str = "cpu"  # "cpu" or "cuda"; unlike the rest, applies from the next move
    threads: int = 4  # CPU threads per forward pass; also from the next move
    # Matchmaking: when idle, challenge a random online bot (one challenge at a time).
    match_enabled: bool = False
    match_minutes: float = 3.0
    match_increment: int = 2
    match_rated: bool = False
    match_rating_range: int = 300  # only bots within this of our rating at that speed; 0: any
    match_idle_minutes: float = 2.0  # idle this long first, so a friend's challenge can still find us free
    # At most one challenge this often, whatever became of the last one. Lichess allows 200 challenges to bots a
    # day per account, refused ones included, and every one after that gets a 429; 10 minutes is at most 144.
    match_gap_minutes: float = 10.0

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


# (minimum, maximum) for numbers; a tuple of choices for strings.
_LIMITS = {
    "mode": ("policy", "search"), "max_nodes": (1, 1_000_000), "max_seconds": (0.0, 600.0),
    "c_puct": (0.1, 20.0), "batch": (1, 256), "temperature": (0.0, 5.0), "temperature_plies": (0, 400),
    "accept_mode": ("auto", "manual"), "max_games": (1, 20), "draw_below": (0.0, 1.0),
    "device": ("cpu", "cuda"), "threads": (1, os.cpu_count() or 64),
    "match_minutes": (0.25, 180.0), "match_increment": (0, 60), "match_rating_range": (0, 3000),
    "match_idle_minutes": (0.0, 1440.0), "match_gap_minutes": (1.0, 1440.0),
}


def _coerce(name: str, value, default):
    """`value` checked against the type of `default` and the limits for `name`."""
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true or false")
        return value
    if isinstance(default, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if isinstance(default, int):
            if value != int(value):
                raise ValueError(f"{name} must be a whole number")
            value = int(value)
        else:
            value = float(value)
        low, high = _LIMITS[name]
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}")
        return value
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ValueError(f"{name} must be text")
        if name in _LIMITS and value not in _LIMITS[name]:
            raise ValueError(f"{name} must be one of {', '.join(_LIMITS[name])}")
        if name == "greeting" and len(value) > 140:
            raise ValueError("greeting must be at most 140 characters (Lichess's chat limit)")
        return value
    if isinstance(default, list):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{name} must be a list of text")
        value = [v.strip() for v in value if v.strip()]
        if name == "speeds" and any(v not in SPEEDS for v in value):
            raise ValueError(f"speeds must be among {', '.join(SPEEDS)}")
        return value
    raise ValueError(f"can't set {name}")


def updated_settings(settings: Settings, patch: dict, model_ids: set[str]) -> Settings:
    """A copy of `settings` with `patch` applied; ValueError naming the first bad field."""
    new = copy.deepcopy(settings)
    for name, value in patch.items():
        if name == "play":
            if not isinstance(value, dict):
                raise ValueError("play must be an object")
            for key, v in value.items():
                if key not in PlaySettings.__dataclass_fields__:
                    raise ValueError(f"unknown setting play.{key}")
                setattr(new.play, key, _coerce(key, v, getattr(new.play, key)))
        elif name == "model":
            if value != "latest" and value not in model_ids:
                raise ValueError(f"no checkpoint {value!r}")
            new.model = value
        elif name in Settings.__dataclass_fields__:
            setattr(new, name, _coerce(name, value, getattr(new, name)))
        else:
            raise ValueError(f"unknown setting {name}")
    if new.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("there's no CUDA GPU on this machine")
    if round(new.match_minutes * 60) not in CLOCK_LIMITS:
        raise ValueError("matchmaking minutes must be ¼, ½, ¾, 1, 1½ or a whole number up to 180")
    if speed_of(new.match_minutes * 60, new.match_increment) == "ultraBullet":
        raise ValueError("bots can't play UltraBullet; give matchmaking a longer clock")
    return new


def _duration(seconds: float) -> str:
    """'45 s' or, from two minutes up, '14 min'."""
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min"


def bot_summary(user: dict) -> dict:
    """The parts of a Lichess user the dashboard and matchmaking use."""
    perfs = {}
    for speed in RATED_SPEEDS:
        perf = (user.get("perfs") or {}).get(speed)
        if isinstance(perf, dict) and perf.get("games"):
            perfs[speed] = {"rating": perf.get("rating", DEFAULT_RATING), "games": perf["games"],
                            "prov": bool(perf.get("prov"))}
    return {"id": user["id"], "username": user.get("username") or user["id"], "perfs": perfs,
            "games": sum(p["games"] for p in perfs.values()), "verified": bool(user.get("verified")),
            "created_at": user.get("createdAt"), "bio": ((user.get("profile") or {}).get("bio") or "")[:300]}


def pick_opponent(bots: list[dict], speed: str, our_rating: int, rating_range: int, exclude: set[str],
                  rng: random.Random) -> dict | None:
    """A random bot that has played `speed` and is rated within `rating_range` of us (0: any rating)."""
    fits = [b for b in bots if b["id"] not in exclude and speed in b["perfs"]
            and (not rating_range or abs(b["perfs"][speed]["rating"] - our_rating) <= rating_range)]
    return rng.choice(fits) if fits else None


def challenge_verdict(challenge: dict, settings: Settings, busy: int) -> str | None:
    """None to accept, else the Lichess decline reason."""
    if not settings.accept_challenges:
        return "later"
    if challenge["variant"]["key"] not in ("standard", "fromPosition"):
        return "standard"
    speed = challenge["speed"]
    if speed not in settings.speeds:
        allowed = [SPEEDS.index(s) for s in settings.speeds]
        here = SPEEDS.index(speed) if speed in SPEEDS else -1
        if allowed and here < min(allowed):
            return "tooFast"
        if allowed and here > max(allowed):
            return "tooSlow"
        return "timeControl"
    if challenge.get("rated") and not settings.allow_rated:
        return "casual"
    if not challenge.get("rated") and not settings.allow_casual:
        return "rated"
    challenger = challenge["challenger"]
    is_bot = challenger.get("title") == "BOT"
    if is_bot and not settings.allow_bots:
        return "noBot"
    if not is_bot and not settings.allow_humans:
        return "onlyBot"
    if settings.allowed_users and challenger["id"].lower() not in {u.lower() for u in settings.allowed_users}:
        return "generic"
    if busy >= settings.max_games:
        return "later"
    return None


def summarize(records: list[dict]) -> dict:
    """Wins, draws and losses overall and by opponent, by checkpoint and mode, and by speed."""
    def tally(rows):
        wins = sum(r["score"] == 1 for r in rows)
        draws = sum(r["score"] == 0.5 for r in rows)
        losses = sum(r["score"] == 0 for r in rows)
        games = wins + draws + losses
        return {"games": games, "wins": wins, "draws": draws, "losses": losses,
                "score": round((wins + draws / 2) / games, 3) if games else None}

    played = [r for r in records if r.get("score") is not None]

    def grouped(key):
        groups: dict[str, list] = {}
        for r in played:
            groups.setdefault(key(r), []).append(r)
        return [{"key": k, **tally(v)} for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))]

    return {
        "totals": {**tally(played), "aborted": len(records) - len(played)},
        "by_opponent": grouped(lambda r: r["opponent"]["name"]),
        "by_model": grouped(lambda r: f"{r['model']} · {r['play']['mode']}"),
        "by_speed": grouped(lambda r: r["speed"]),
    }


@dataclass
class LiveGame:
    id: str
    started_at: float
    color: bool | None = None  # chess.WHITE / chess.BLACK, known once gameFull arrives
    opponent: dict = field(default_factory=dict)
    speed: str = ""
    rated: bool = False
    clock: dict | None = None  # initial and increment, in ms; None for correspondence
    initial_fen: str = chess.STARTING_FEN
    board: chess.Board | None = None
    settings: Settings | None = None
    model: str = ""
    network: Network | None = None
    status: str = "started"
    winner: str | None = None
    times: dict = field(default_factory=dict)  # wtime, btime, winc, binc in ms
    times_at: float = 0.0  # when `times` arrived (epoch seconds)
    thinking: bool = False
    last: dict | None = None  # our last Choice, as JSON
    evals: list = field(default_factory=list)  # [ply, our expected score] after each of our moves
    think_seconds: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    devices: dict = field(default_factory=dict)  # moves thought on each device
    chat: list = field(default_factory=list)
    moved_at_ply: int = -1
    ply_since: float = 0.0  # when the board last gained a move (or the game began)
    abort_tried: float = float("-inf")  # when we last asked Lichess to abort a game that never started
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    task: asyncio.Task | None = None

    def color_name(self) -> str:
        return "white" if self.color == chess.WHITE else "black"

    def to_json(self) -> dict:
        board = self.board or chess.Board(self.initial_fen)
        sans, replay = [], chess.Board(self.initial_fen)
        for move in board.move_stack:
            sans.append(replay.san(move))
            replay.push(move)
        last = board.peek() if board.move_stack else None
        king = board.king(board.turn) if board.is_check() else None
        svg = chess.svg.board(board, orientation=self.color if self.color is not None else chess.WHITE,
                              lastmove=last, check=king, size=360)
        return {
            "id": self.id, "url": f"https://lichess.org/{self.id}", "color": self.color_name() if self.color is not None else None,
            "svg": svg,
            "opponent": self.opponent, "speed": self.speed, "rated": self.rated, "clock": self.clock,
            "fen": board.fen(), "last_move": last.uci() if last else None,
            "turn": "white" if board.turn == chess.WHITE else "black", "check": board.is_check(),
            "moves": sans, "status": self.status, "times": self.times, "times_at": self.times_at,
            "thinking": self.thinking, "last": self.last, "evals": self.evals, "model": self.model,
            "play": self.settings.play.to_json() if self.settings else None,
            "mean_think": round(float(np.mean(self.think_seconds)), 3) if self.think_seconds else None,
            "devices": self.devices, "chat": self.chat[-8:], "started_at": self.started_at,
        }


class _Ring(logging.Handler):
    """Keeps the last log lines for the dashboard."""

    def __init__(self, size: int = 300):
        super().__init__()
        self.lines: deque = deque(maxlen=size)

    def emit(self, record):
        self.lines.append({"t": record.created, "level": record.levelname.lower(), "msg": record.getMessage()})


class Bot:
    def __init__(self, lichess: Lichess, models: ModelCache, state_dir: Path, extra_models: list[Path] = (),
                 think_threads: int = 4, command: str | None = None):
        self.li = lichess
        self.command = command  # how this process was started, for the dashboard
        self.cwd = os.getcwd()
        self.models = models
        self.extra_models = list(extra_models)
        self.dir = state_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.settings = self._load_settings()
        self.records = [json.loads(line) for line in self._read_lines(self.dir / "games.jsonl")]
        self.account: dict | None = None
        self.status = "starting"
        self.problem: str | None = None  # what's wrong, in words, if something is
        self.started_at = time.time()
        self.games: dict[str, LiveGame] = {}
        self.incoming: dict[str, dict] = {}  # challenges waiting for a click (manual mode)
        self.outgoing: dict[str, dict] = {}
        self._starting: set[str] = set()  # accepted, gameStart not seen yet
        self._finish_info: dict[str, dict] = {}  # gameFinish events: rating changes
        self.pool = ThreadPoolExecutor(max_workers=think_threads, thread_name_prefix="think")
        self.ring = _Ring()
        logging.getLogger("chess_policy_value").addHandler(self.ring)
        self._checkpoints: list[dict] = []
        self._checkpoints_at = 0.0
        # Outgoing challenges and what came of them
        self._sent_at: dict[str, float] = {}  # challenge id -> when we sent it
        self._withdraw_when_full: set[str] = set()  # withdrawn once max_games games are under way
        self.challenge_lifetime = CHALLENGE_LIFETIME + 5  # after this, an unanswered one is gone from Lichess
        self.no_start_after = NO_START_AFTER
        self.answers: dict[str, dict] = {}  # user id -> how they last answered us: declined, or no answer
        self._bots: list[dict] = []
        self._bots_at = float("-inf")
        self._bots_lock = asyncio.Lock()
        # Matchmaking
        self.rng = random.Random()
        self.match_note = "off"
        self._match_challenge: str | None = None
        self._match_next = 0.0
        self._match_backoff = 0.0
        self._match_limit = ""  # what Lichess said when it last rate-limited matchmaking
        self._cooldown: dict[str, float] = {}  # user id -> no matchmaking challenge to them before then
        self._idle_since = time.time()
        self.chore_every = 2.0  # seconds

    # Persistence

    @staticmethod
    def _read_lines(path: Path) -> list[str]:
        try:
            return [line for line in path.read_text().splitlines() if line.strip()]
        except FileNotFoundError:
            return []

    def _load_settings(self) -> Settings:
        path = self.dir / "settings.json"
        if not path.exists():
            return Settings()
        saved = json.loads(path.read_text())
        settings = Settings()
        for key, value in saved.items():  # one at a time, so one bad value doesn't lose the rest
            if key == "model":
                continue
            try:
                settings = updated_settings(settings, {key: value}, set())
            except ValueError as e:
                log.warning("ignoring the saved setting %s (%s)", key, e)
        settings.model = saved.get("model", "latest")  # checked against the checkpoints when a game starts
        return settings

    def _save_settings(self) -> None:
        tmp = self.dir / "settings.json.tmp"
        tmp.write_text(json.dumps(self.settings.to_json(), indent=2))
        tmp.replace(self.dir / "settings.json")

    # Checkpoints

    def checkpoints(self, max_age: float = 30) -> list[dict]:
        if time.monotonic() - self._checkpoints_at > max_age:
            self._checkpoints = find_checkpoints(self.models.runs, self.extra_models)
            self._checkpoints_at = time.monotonic()
        return self._checkpoints

    def resolve_model(self, choice: str) -> str | None:
        """The checkpoint id `choice` stands for now, or None if there isn't one."""
        checkpoints = self.checkpoints(max_age=0)
        if choice != "latest" and any(c["id"] == choice for c in checkpoints):
            return choice
        if choice != "latest":
            log.warning("checkpoint %s is gone; using the newest instead", choice)
        newest = max(checkpoints, key=lambda c: c["mtime"], default=None)
        return newest["id"] if newest else None

    # Main loop

    async def run(self) -> None:
        await self._sign_in()
        chores = asyncio.create_task(self._chores(), name="chores")
        try:
            await self._events()
        finally:
            chores.cancel()

    async def _events(self) -> None:
        backoff = 1.0

        def connected():  # the stream is open; events come only when something happens
            nonlocal backoff
            log.info("connected to Lichess as %s", self.account["username"])
            self.status, self.problem, backoff = "online", None, 1.0

        while True:
            try:
                self.status = "connecting"
                async for event in self.li.events(on_open=connected):
                    await self._on_event(event)
                self.status = "reconnecting"
                log.info("event stream closed; reconnecting")
            except asyncio.CancelledError:
                raise
            except RateLimited as e:
                self.status, self.problem = "rate limited", f"Lichess said slow down ({e.message}); waiting a minute"
                log.warning("rate limited by Lichess (%s); waiting 60 s", e.message)
                await asyncio.sleep(60)
            except (aiohttp.ClientError, asyncio.TimeoutError, LichessError, ValueError) as e:
                self.status, self.problem = "reconnecting", f"event stream: {e!r}"
                log.warning("event stream failed (%r); retrying in %.0f s", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def _sign_in(self) -> None:
        """Wait until the token works and belongs to a BOT account."""
        while True:
            try:
                self.account = await self.li.account()
            except asyncio.CancelledError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, LichessError) as e:
                self.status = "signed out"
                self.problem = ("Lichess rejected the token" if isinstance(e, LichessError) and e.status == 401
                                else f"can't reach Lichess: {e!r}")
                log.warning("%s; retrying in 30 s", self.problem)
                await asyncio.sleep(30)
                continue
            self.li.identify(self.account["username"])
            if self.account.get("title") == "BOT":
                return
            self.status = "not a bot"
            self.problem = (f"{self.account['username']} is not a BOT account yet: run "
                            "`python -m chess_policy_value.lichess_bot upgrade` (irreversible)")
            log.warning(self.problem)
            await asyncio.sleep(60)

    async def refresh_account(self) -> None:
        try:
            self.account = await self.li.account()
        except (aiohttp.ClientError, asyncio.TimeoutError, LichessError) as e:
            log.warning("couldn't refresh the account: %r", e)

    async def _on_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "gameStart":
            info = event["game"]
            game_id = info.get("gameId") or info["id"]
            self._starting.discard(game_id)
            self.incoming.pop(game_id, None)
            ours = self._forget_outgoing(game_id)
            if ours:
                log.info("%s accepted our challenge", (ours.get("destUser") or {}).get("name", "?"))
            if game_id not in self.games:
                self._start_game(game_id)
            await self._withdraw_if_full()
        elif kind == "gameFinish":
            info = event["game"]
            game_id = info.get("gameId") or info["id"]
            self._finish_info[game_id] = info
            if game_id in self.games:
                self.games[game_id].finished.set()
        elif kind == "challenge":
            await self._on_challenge(event["challenge"])
        elif kind == "challengeCanceled":
            ch = event["challenge"]
            if self.incoming.pop(ch["id"], None) or self._forget_outgoing(ch["id"]):
                log.info("challenge %s was cancelled", ch["id"])
        elif kind == "challengeDeclined":
            ch = event["challenge"]
            self._forget_outgoing(ch["id"])
            dest = ch.get("destUser") or {}
            reason = ch.get("declineReasonKey") or "generic"
            log.info("%s declined our challenge: %s", dest.get("name", "?"), ch.get("declineReason", reason))
            if dest.get("id"):
                self.answers[dest["id"]] = {"answer": "declined", "reason": reason,
                                            "text": ch.get("declineReason", ""), "at": time.time()}
                self._cooldown[dest["id"]] = time.time() + (20 * 60 if reason.lower() == "later" else 3600)

    def busy(self) -> int:
        return len(self.games) + len(self._starting)

    async def _on_challenge(self, ch: dict) -> None:
        challenger = ch["challenger"]
        if self.account and challenger["id"] == self.account["id"]:
            self.outgoing[ch["id"]] = ch
            self._sent_at.setdefault(ch["id"], time.time())
            return
        desc = (f"{challenger['name']} ({challenger.get('rating', '?')}) challenges: "
                f"{ch['timeControl'].get('show', ch['speed'])} {'rated' if ch.get('rated') else 'casual'}")
        reason = challenge_verdict(ch, self.settings, self.busy())
        if reason:
            log.info("%s; declining (%s)", desc, reason)
            await self._quietly(self.li.decline_challenge(ch["id"], reason))
        elif self.settings.accept_mode == "manual":
            self.incoming[ch["id"]] = ch
            log.info("%s; waiting for you to accept or decline in the dashboard", desc)
        else:
            log.info("%s; accepting", desc)
            await self.accept(ch["id"])

    async def _quietly(self, call) -> bool:
        try:
            await call
            return True
        except (aiohttp.ClientError, asyncio.TimeoutError, LichessError) as e:
            log.warning("Lichess refused: %r", e)
            return False

    # Dashboard actions

    async def accept(self, challenge_id: str) -> None:
        self.incoming.pop(challenge_id, None)
        self._starting.add(challenge_id)
        try:
            await self.li.accept_challenge(challenge_id)
        except BaseException:
            self._starting.discard(challenge_id)
            raise

    async def decline(self, challenge_id: str, reason: str = "generic") -> None:
        self.incoming.pop(challenge_id, None)
        await self.li.decline_challenge(challenge_id, reason)

    async def cancel(self, challenge_id: str) -> None:
        await self.li.cancel_challenge(challenge_id)
        self._forget_outgoing(challenge_id)

    async def challenge(self, username: str, *, rated: bool, color: str, minutes: float | None,
                        increment: int | None, days: int | None, withdraw_when_full: bool = False,
                        why: str = "") -> dict:
        if days is not None:
            ch = await self.li.create_challenge(username, rated=rated, color=color, days=days)
        else:
            ch = await self.li.create_challenge(username, rated=rated, color=color,
                                                clock_limit=round(minutes * 60), clock_increment=increment)
        self.outgoing[ch["id"]] = ch
        self._sent_at[ch["id"]] = time.time()
        if withdraw_when_full:
            self._withdraw_when_full.add(ch["id"])
        log.info("challenged %s (%s %s)%s", username, ch.get("timeControl", {}).get("show", ch.get("speed")),
                 "rated" if rated else "casual", f" {why}" if why else "")
        return ch

    async def challenge_bots(self, usernames: list[str], *, rated: bool, color: str, minutes: float | None,
                             increment: int | None, days: int | None) -> dict:
        """Challenge each of `usernames`; once max_games games are under way, the rest are withdrawn."""
        if self.busy() >= self.settings.max_games:
            raise ValueError(f"already playing {self.busy()} game(s), as many as \"games at once\" allows")
        sent, failed = [], []
        for i, username in enumerate(usernames):
            try:
                ch = await self.challenge(username, rated=rated, color=color, minutes=minutes, increment=increment,
                                          days=days, withdraw_when_full=True, why="from the online list")
                sent.append(ch["id"])
            except RateLimited as e:
                failed += [{"username": u, "error": f"Lichess is rate-limiting challenges ({e.message}); try later"}
                           for u in usernames[i:]]
                break
            except LichessError as e:
                failed.append({"username": username, "error": e.message})
        return {"sent": sent, "failed": failed}

    def _forget_outgoing(self, challenge_id: str) -> dict | None:
        self._sent_at.pop(challenge_id, None)
        self._withdraw_when_full.discard(challenge_id)
        return self.outgoing.pop(challenge_id, None)

    async def _withdraw_if_full(self) -> None:
        """Withdraw the challenges sent to fill free slots once there are none."""
        if self.busy() < self.settings.max_games:
            return
        for cid in [c for c in self._withdraw_when_full if c in self.outgoing]:
            who = (self.outgoing[cid].get("destUser") or {}).get("name", "?")
            log.info("withdrawing the challenge to %s: %d game(s) under way, as many as allowed", who, self.busy())
            await self._quietly(self.li.cancel_challenge(cid))
            self._forget_outgoing(cid)

    # Online bots and matchmaking

    async def online_bots(self, max_age: float = 60) -> list[dict]:
        async with self._bots_lock:
            if time.monotonic() - self._bots_at > max_age:
                me = (self.account or {}).get("id")
                users = await self.li.online_bots()
                self._bots = [bot_summary(u) for u in users if u.get("id") and u["id"] != me
                              and not u.get("disabled") and not u.get("tosViolation")]
                self._bots_at = time.monotonic()
        return self._bots

    def our_rating(self, speed: str) -> int:
        """Our rating at `speed`. Without games there, Lichess shows a placeholder (3000 ± 500 for this
        account), so use the speed we've played most instead, or 1500 if we haven't played at all."""
        perfs = {k: v for k, v in ((self.account or {}).get("perfs") or {}).items()
                 if k in RATED_SPEEDS and isinstance(v, dict) and v.get("games")}
        perf = perfs.get(speed) or max(perfs.values(), key=lambda p: p["games"], default=None)
        return perf.get("rating", DEFAULT_RATING) if perf else DEFAULT_RATING

    def our_games(self, speed: str) -> int:
        perf = ((self.account or {}).get("perfs") or {}).get(speed)
        return perf.get("games", 0) if isinstance(perf, dict) else 0

    def bots_view(self) -> dict:
        """The online list for the dashboard, with our record against each bot."""
        vs: dict[str, list[int]] = {}
        for r in self.records:
            if r.get("score") is not None and r["opponent"].get("id"):
                tally = vs.setdefault(r["opponent"]["id"], [0, 0, 0])
                tally[{1.0: 0, 0.5: 1, 0.0: 2}[r["score"]]] += 1
        age = time.monotonic() - self._bots_at
        return {"fetched_ago": round(age) if age != float("inf") else None,
                "ours": {s: self.our_rating(s) for s in RATED_SPEEDS},
                "our_games": {s: self.our_games(s) for s in RATED_SPEEDS},
                "bots": [{**b, "vs": vs.get(b["id"])} for b in self._bots]}

    async def _chores(self) -> None:
        """Every couple of seconds: let unanswered challenges lapse, abort games that never start, and matchmake."""
        while True:
            await asyncio.sleep(self.chore_every)
            try:
                await self._expire_outgoing()
                await self._abort_unstarted()
                await self._matchmake()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - keep the chores going whatever one of them hits
                log.exception("chores failed")

    async def _expire_outgoing(self) -> None:
        """Forget real-time challenges nobody answered: Lichess drops them after CHALLENGE_LIFETIME s."""
        now = time.time()
        for cid, ch in list(self.outgoing.items()):
            if (ch.get("timeControl") or {}).get("type") != "clock":
                continue  # correspondence challenges wait until answered or cancelled
            if now - self._sent_at.get(cid, now) < self.challenge_lifetime:
                continue
            dest = ch.get("destUser") or {}
            log.info("no answer from %s; the challenge lapsed", dest.get("name", "?"))
            self._forget_outgoing(cid)
            if dest.get("id"):
                self.answers[dest["id"]] = {"answer": "no answer", "at": now}
                self._cooldown[dest["id"]] = now + 3600
            try:  # in case Lichess still holds it; usually it's gone already
                await self.li.cancel_challenge(cid)
            except (aiohttp.ClientError, asyncio.TimeoutError, LichessError):
                pass

    async def _abort_unstarted(self) -> None:
        """Abort a real-time game whose opponent hasn't made its first move after no_start_after seconds.

        Lichess allows an abort until both sides have moved. Correspondence games are left alone."""
        now = time.time()
        for game in list(self.games.values()):
            board = game.board
            if (game.clock is None or board is None or game.status not in ONGOING or len(board.move_stack) >= 2
                    or board.turn == game.color or now - game.ply_since < self.no_start_after
                    or now - game.abort_tried < self.no_start_after):
                continue
            game.abort_tried = now
            log.info("game %s: %s hasn't made a first move in %s; aborting", game.id,
                     game.opponent.get("name") or "the opponent", _duration(now - game.ply_since))
            await self._quietly(self.li.abort(game.id))

    async def _matchmake(self) -> None:
        s, now = self.settings, time.time()
        if not s.match_enabled:
            self.match_note = "off"
            return
        if self.status != "online":
            self.match_note = "waiting for the connection to Lichess"
            return
        if self.busy() or self.incoming:
            self.match_note = "waiting: a game is under way or a challenge awaits you"
            return
        if self.outgoing:
            pending = self.outgoing.get(self._match_challenge or "")
            name = (pending.get("destUser") or {}).get("name", "?") if pending else None
            self.match_note = f"waiting for {name} to answer" if name else "waiting for an answer to a challenge"
            return
        idle_left = self._idle_since + s.match_idle_minutes * 60 - now
        if idle_left > 0:
            self.match_note = f"challenging a bot once idle for {_duration(idle_left)} more"
            return
        if now < self._match_next:
            if self._match_backoff:
                self.match_note = (f"Lichess is limiting challenges ({self._match_limit}); "
                                   f"trying again in {_duration(self._match_next - now)}")
            elif not self.match_note.startswith("no online bot"):
                self.match_note = f"next challenge in {_duration(self._match_next - now)}"
            return

        speed = speed_of(s.match_minutes * 60, s.match_increment)
        ours = self.our_rating(speed)
        try:
            bots = await self.online_bots(max_age=120)
        except (aiohttp.ClientError, asyncio.TimeoutError, LichessError) as e:
            self.match_note = f"couldn't list the online bots ({e!r}); trying again in a minute"
            self._match_next = now + 60
            return
        exclude = {u for u, until in self._cooldown.items() if until > now}
        pick = pick_opponent(bots, speed, ours, s.match_rating_range, exclude, self.rng)
        if pick is None:
            within = f" within {s.match_rating_range} of our {ours}" if s.match_rating_range else ""
            self.match_note = (f"no online bot fits ({len(bots)} online; none free that has played {speed}"
                               f"{within}); looking again in 2 min")
            self._match_next = now + 120
            return
        gap = s.match_gap_minutes * 60  # counted from every request, whatever the answer
        try:
            ch = await self.challenge(pick["username"], rated=s.match_rated, color="random", minutes=s.match_minutes,
                                      increment=s.match_increment, days=None, withdraw_when_full=True,
                                      why="by matchmaking")
        except RateLimited as e:
            self._match_backoff = min(max(self._match_backoff * 2, 600.0), 7200.0)
            self._match_next = now + max(self._match_backoff, gap)
            self._match_limit = e.message
            log.warning("matchmaking: Lichess is rate-limiting challenges (%s); pausing %s",
                        e.message, _duration(self._match_next - now))
            return
        except LichessError as e:
            log.info("matchmaking: Lichess refused a challenge to %s: %s", pick["username"], e.message)
            self._cooldown[pick["id"]] = now + 6 * 3600
            self._match_next = now + gap
            return
        self._match_backoff = 0.0
        self._match_challenge = ch["id"]
        self._match_next = now + gap
        self.match_note = f"waiting for {pick['username']} to answer"

    def update_settings(self, patch: dict) -> Settings:
        ids = {c["id"] for c in self.checkpoints(max_age=0)}
        self.settings = updated_settings(self.settings, patch, ids)
        self._save_settings()
        log.info("settings saved: %s", json.dumps(patch))
        return self.settings

    # Games

    def _start_game(self, game_id: str) -> None:
        game = LiveGame(game_id, time.time())
        self.games[game_id] = game
        game.task = asyncio.create_task(self._play(game), name=f"game-{game_id}")

    async def _play(self, game: LiveGame) -> None:
        backoff = 1.0
        try:
            while game.status in ONGOING:
                try:
                    async for msg in self.li.game(game.id):
                        kind = msg.get("type")
                        if kind == "gameFull":
                            if game.board is None:
                                await self._setup(game, msg)
                            await self._on_state(game, msg["state"])
                        elif kind == "gameState":
                            await self._on_state(game, msg)
                        elif kind == "chatLine":
                            game.chat.append({"user": msg.get("username"), "text": msg.get("text"), "room": msg.get("room")})
                        elif kind == "opponentGone":
                            self._on_opponent_gone(game, msg)
                        if game.status not in ONGOING:
                            break
                    backoff = 1.0
                except asyncio.CancelledError:
                    raise
                except LichessError as e:
                    if e.status == 404:
                        log.warning("game %s not found", game.id)
                        game.status = "unknownFinish"
                        break
                    log.warning("game %s stream: %r; retrying", game.id, e)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 30)
                except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                    log.warning("game %s stream: %r; reconnecting", game.id, e)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 30)
        finally:
            await self._finish(game)

    async def _setup(self, game: LiveGame, full: dict) -> None:
        me = self.account["id"]
        game.color = chess.WHITE if full["white"].get("id") == me else chess.BLACK
        opponent = full["black"] if game.color == chess.WHITE else full["white"]
        game.opponent = {"id": opponent.get("id"), "name": opponent.get("name") or f"AI level {opponent.get('aiLevel')}",
                         "rating": opponent.get("rating"), "title": opponent.get("title"),
                         "provisional": opponent.get("provisional", False)}
        game.speed = full.get("speed", "")
        game.rated = bool(full.get("rated"))
        clock = full.get("clock")
        game.clock = {"initial": clock["initial"], "increment": clock["increment"]} if clock else None
        fen = full.get("initialFen", "startpos")
        game.initial_fen = chess.STARTING_FEN if fen in ("startpos", "", None) else fen
        game.board = chess.Board(game.initial_fen)
        game.ply_since = time.time()
        game.settings = copy.deepcopy(self.settings)
        game.model = self.resolve_model(game.settings.model) or ""
        loop = asyncio.get_running_loop()
        try:
            if not game.model:
                raise FileNotFoundError("no checkpoints found")
            game.network = await loop.run_in_executor(self.pool, self.models.get, game.model, self.settings.device)
        except Exception as e:  # noqa: BLE001 - any failure to load means we can't play this game
            log.error("game %s: can't load a model (%r); aborting", game.id, e)
            if not await self._quietly(self.li.abort(game.id)):
                await self._quietly(self.li.resign(game.id))
            game.status = "aborted"
            return
        log.info("game %s: %s vs %s (%s), %s %s, playing %s with %s", game.id, game.color_name(),
                 game.opponent["name"], game.opponent.get("rating"), game.speed,
                 "rated" if game.rated else "casual", game.settings.play.mode, game.model)
        if game.settings.greeting:
            await self._quietly(self.li.chat(game.id, game.settings.greeting))

    async def _on_state(self, game: LiveGame, state: dict) -> None:
        if game.network is None:
            return
        board = chess.Board(game.initial_fen)
        for uci in state.get("moves", "").split():
            board.push_uci(uci)
        if game.board is None or len(board.move_stack) != len(game.board.move_stack):
            game.ply_since = time.time()  # a reconnect resends the same moves, which doesn't count
        game.board = board
        game.times = {k: state.get(k) for k in ("wtime", "btime", "winc", "binc")}
        game.times_at = time.time()
        game.status = state.get("status", game.status)
        game.winner = state.get("winner")
        if game.status not in ONGOING or board.turn != game.color or game.moved_at_ply == len(board.move_stack):
            return
        their_offer = state.get("bdraw" if game.color == chess.WHITE else "wdraw", False)
        await self._move(game, bool(their_offer))

    async def _move(self, game: LiveGame, draw_offered: bool) -> None:
        board, play = game.board, game.settings.play
        white = game.color == chess.WHITE
        if game.clock is None:
            remaining, increment = None, 0
        else:
            remaining = game.times["wtime" if white else "btime"]
            increment = game.times["winc" if white else "binc"] or 0
        budget = move_budget(remaining, increment, play.max_seconds) if play.mode == "search" else 0.0
        device, threads = self.settings.device, self.settings.threads  # compute settings apply at once
        loop = asyncio.get_running_loop()
        game.thinking = True
        try:
            try:
                choice = await loop.run_in_executor(self.pool, think, self.models, game.model, device, threads,
                                                    board.copy(), play, budget, game.rng)
            except Exception as e:  # noqa: BLE001 - e.g. out of GPU memory: think on the CPU this time
                log.error("game %s: thinking on %s failed (%r); using the CPU", game.id, device, e)
                device = "cpu"
                choice = await loop.run_in_executor(self.pool, think, self.models, game.model, device, threads,
                                                    board.copy(), play, budget, game.rng)
        finally:
            game.thinking = False
        game.devices[device] = game.devices.get(device, 0) + 1

        after = board.copy()
        after.push(choice.move)
        drawish = draw_offered or after.is_repetition(3) or after.halfmove_clock >= 100
        offer = drawish and choice.expected_score < game.settings.draw_below
        if offer:
            log.info("game %s: %s at expected score %.2f", game.id,
                     "accepting the draw offer" if draw_offered else "claiming the draw", choice.expected_score)

        for attempt in range(3):
            try:
                await self.li.move(game.id, choice.move.uci(), offering_draw=offer)
                game.moved_at_ply = len(board.move_stack)
                break
            except LichessError as e:
                log.warning("game %s: move %s refused: %s", game.id, choice.move.uci(), e)
                break
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                log.warning("game %s: move %s failed (%r)%s", game.id, choice.move.uci(), e,
                            "; retrying" if attempt < 2 else "")
                await asyncio.sleep(0.5)
        game.last = choice.to_json()
        game.evals.append([len(board.move_stack), round(choice.expected_score, 4)])
        game.think_seconds.append(choice.seconds)
        game.nodes.append(choice.nodes)

    def _on_opponent_gone(self, game: LiveGame, msg: dict) -> None:
        if not msg.get("gone"):
            return
        wait = msg.get("claimWinInSeconds")
        if wait is None:
            return
        log.info("game %s: opponent left; claiming the win in %s s", game.id, wait)

        async def claim():
            await asyncio.sleep(wait + 1)
            if game.status in ONGOING:
                await self._quietly(self.li.claim_victory(game.id))
        asyncio.create_task(claim())

    async def _finish(self, game: LiveGame) -> None:
        try:
            if game.color is not None:  # wait briefly for gameFinish, which has the rating change
                try:
                    await asyncio.wait_for(game.finished.wait(), 5)
                except asyncio.TimeoutError:
                    pass
            info = self._finish_info.pop(game.id, {})
            status = game.status if game.status not in ONGOING else (info.get("status") or {}).get("name", "unknownFinish")
            winner = game.winner or info.get("winner")
            if game.color is None:
                log.info("game %s ended before it started (%s)", game.id, status)
                return
            if status in ("aborted", "noStart"):
                score = None
            elif winner:
                score = 1.0 if winner == game.color_name() else 0.0
            else:
                score = 0.5
            board = game.board or chess.Board(game.initial_fen)
            record = {
                "id": game.id, "url": f"https://lichess.org/{game.id}",
                "started": round(game.started_at), "ended": round(time.time()),
                "color": game.color_name(), "opponent": game.opponent, "speed": game.speed, "rated": game.rated,
                "clock": game.clock, "status": status, "winner": winner, "score": score,
                "rating_diff": info.get("ratingDiff"), "rating": info.get("rating"),
                "plies": len(board.move_stack), "initial_fen": game.initial_fen,
                "moves": [m.uci() for m in board.move_stack],
                "model": game.model, "play": game.settings.play.to_json() if game.settings else None,
                "evals": game.evals,
                "mean_think": round(float(np.mean(game.think_seconds)), 3) if game.think_seconds else None,
                "mean_nodes": round(float(np.mean(game.nodes)), 1) if game.nodes else None,
                "devices": game.devices,
            }
            with open(self.dir / "games.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            self.records.append(record)
            result = {1.0: "won", 0.5: "drew", 0.0: "lost", None: "aborted"}[score]
            log.info("game %s: %s against %s (%s)", game.id, result, game.opponent.get("name"), status)
            await self.refresh_account()
        finally:
            self.games.pop(game.id, None)
            if not self.games:
                self._idle_since = time.time()

    async def resign(self, game_id: str) -> None:
        await self.li.resign(game_id)

    async def abort(self, game_id: str) -> None:
        await self.li.abort(game_id)

    # Dashboard view

    def state(self) -> dict:
        account = self.account or {}
        perfs = {k: v for k, v in (account.get("perfs") or {}).items()
                 if k in SPEEDS and isinstance(v, dict) and v.get("games")}
        return {
            "now": time.time(),
            "bot": {
                "status": self.status, "problem": self.problem, "started_at": self.started_at,
                "username": account.get("username"), "title": account.get("title"),
                "url": account.get("url"), "perfs": perfs, "lichess": self.li.base_url,
                "busy": self.busy(), "device": self.settings.device, "devices": devices(),
                "loaded": self.models.loaded(), "command": self.command, "cwd": self.cwd,
            },
            "settings": self.settings.to_json(),
            "checkpoints": sorted(self.checkpoints(), key=lambda c: (c["run"], c["positions_m"] or 0, c["name"])),
            "games": [g.to_json() for g in self.games.values()],
            "incoming": list(self.incoming.values()),
            "outgoing": list(self.outgoing.values()),
            "answers": self.answers,
            "match": {"note": self.match_note, "speed": speed_of(self.settings.match_minutes * 60,
                                                                 self.settings.match_increment)},
            "stats": summarize(self.records),
            "recent": [{k: v for k, v in r.items() if k not in ("moves", "initial_fen")} for r in self.records[-40:][::-1]],
            "log": list(self.ring.lines)[-120:],
        }
