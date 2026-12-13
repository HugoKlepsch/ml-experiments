"""Play the network on Lichess as a bot, with a dashboard.

    python -m chess_policy_value.lichess_bot                 # run the bot and its dashboard
    python -m chess_policy_value.lichess_bot account         # check the token: which account, is it a BOT?
    python -m chess_policy_value.lichess_bot upgrade         # make the account a BOT account (irreversible)

The token is read from $LICHESS_BOT_TOKEN, or else from --token-file
(~/.config/chess_policy_value/lichess_token by default), which should be
readable by you alone. It needs the "Play games with the bot API" (bot:play)
scope. Checkpoints are the model-*.pt files in each run under --runs; the
dashboard picks between them.
"""

import argparse
import asyncio
import logging
import os
import stat
import sys
from pathlib import Path

import torch
from aiohttp import web

from .bot import Bot
from .dashboard import make_app
from .engine import ModelCache
from .lichess import Lichess, LichessError

EXPERIMENT = Path(__file__).resolve().parents[1]
DEFAULT_TOKEN_FILE = Path("~/.config/chess_policy_value/lichess_token").expanduser()

log = logging.getLogger("chess_policy_value.lichess_bot")


def read_token(path: Path) -> str:
    token = os.environ.get("LICHESS_BOT_TOKEN", "").strip()
    if token:
        return token
    if not path.exists():
        sys.exit(f"No Lichess token. Put it in {path} (chmod 600) or in $LICHESS_BOT_TOKEN.\n"
                 "Create one at https://lichess.org/account/oauth/token/create?scopes[]=bot:play"
                 "&description=chess_policy_value+bot while signed in as the bot account.")
    mode = path.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        print(f"warning: {path} is readable by other users; run: chmod 600 {path}", file=sys.stderr)
    token = path.read_text().strip()
    if not token:
        sys.exit(f"{path} is empty")
    return token


def setup_logging(state: Path) -> None:
    state.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger("chess_policy_value")
    root.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(state / "bot.log")):
        handler.setFormatter(fmt)
        root.addHandler(handler)


async def serve(args, token: str) -> None:
    async with Lichess(token, args.lichess_url) as lichess:
        bot = Bot(lichess, ModelCache(args.runs, args.device), args.state, args.model, think_threads=args.games_threads)
        runner = web.AppRunner(make_app(bot, set(args.allow_host)), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, args.host, args.port).start()
        shown = f"[{args.host}]" if ":" in args.host else args.host
        log.info("dashboard at http://%s:%d/", shown, args.port)
        if not bot.checkpoints():
            log.warning("no checkpoints (model-*.pt) under %s: games will be aborted until there are", args.runs)
        try:
            await bot.run()
        finally:
            if bot.games:
                log.warning("stopping with %d game(s) in progress; they'll be lost on time", len(bot.games))
            await runner.cleanup()


async def show_account(args, token: str) -> dict:
    async with Lichess(token, args.lichess_url) as lichess:
        return await lichess.account()


async def upgrade(args, token: str) -> dict:
    async with Lichess(token, args.lichess_url) as lichess:
        return await lichess.upgrade_to_bot()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="run", choices=["run", "account", "upgrade"])
    p.add_argument("--runs", type=Path, default=EXPERIMENT / "runs", help="directory of training runs to offer")
    p.add_argument("--model", type=Path, nargs="*", default=[], help="more checkpoint files to offer")
    p.add_argument("--state", type=Path, default=EXPERIMENT / "runs" / "lichess_bot",
                   help="where settings, the game record and the log go")
    p.add_argument("--device", default="cpu", help="cpu, or cuda once the GPU is free")
    p.add_argument("--threads", type=int, default=4, help="CPU threads per forward pass")
    p.add_argument("--games-threads", type=int, default=4, help="games that can think at the same time")
    p.add_argument("--host", default="127.0.0.1", help="dashboard address; keep it local and tunnel over SSH")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--allow-host", nargs="*", default=[], help="host names the dashboard may be reached by")
    p.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_FILE)
    p.add_argument("--lichess-url", default="https://lichess.org")
    args = p.parse_args()
    token = read_token(args.token_file)

    if args.command == "account":
        account = asyncio.run(show_account(args, token))
        print(f"{account['username']}: {'a BOT account' if account.get('title') == 'BOT' else 'NOT a bot account yet'}")
        for speed, perf in (account.get("perfs") or {}).items():
            if isinstance(perf, dict) and perf.get("games"):
                print(f"  {speed}: {perf['rating']}{'?' if perf.get('prov') else ''} over {perf['games']} games")
        return

    if args.command == "upgrade":
        account = asyncio.run(show_account(args, token))
        name = account["username"]
        if account.get("title") == "BOT":
            print(f"{name} is already a BOT account.")
            return
        print(f"This makes {name} a BOT account, for good: it can't be undone, the account must not have\n"
              f"played any games yet, and from then on it can only play through the Bot API.\n"
              f"Type the username ({name}) to go ahead, anything else to stop: ", end="", flush=True)
        if input().strip().lower() != name.lower():
            print("Stopped; nothing changed.")
            return
        try:
            asyncio.run(upgrade(args, token))
        except LichessError as e:
            sys.exit(f"Lichess refused: {e.message}")
        print(f"{name} is now a BOT account.")
        return

    setup_logging(args.state)
    torch.set_num_threads(args.threads)
    try:
        asyncio.run(serve(args, token))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
