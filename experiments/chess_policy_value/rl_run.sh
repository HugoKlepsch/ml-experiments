#!/usr/bin/env bash
# Actor-critic self-play (rl.py) with the Stockfish ladder alongside it. Meant
# for fatman, started detached from the experiment directory with the starting
# checkpoint and a run directory, plus any rl.py options:
#
#     setsid nohup ./rl_run.sh runs/2026-11-10x128/model-00601.7M.pt runs/rl/2026-11-10x128-ac --games 2000000 \
#         > runs/rl/2026-11-10x128-ac.log 2>&1 < /dev/null &
#
# rl.py trains on the GPU and writes a model-*g.pt every --checkpoint-every
# games, the starting network first. match.py --watch plays each on the CPU,
# LADDER_GAMES a level (default 1,000, as for self-play generations), with
# LADDER_WORKERS processes (default 8, leaving room for rl.py and the bot), into
# matches.jsonl/.pgn in the run directory. Without --avoid-draws: finishing won
# games is something the policy should learn here, not be given.
#
# Run directories go under runs/rl/, two levels down, so the Lichess bot's
# "latest" network never switches to an experiment's checkpoint. Running it
# again resumes from the run's last.pt; the ladder skips what it has played.
set -eo pipefail
model=$1 run=$2
shift 2
cd "$(dirname "$0")"
source ../../setup.bash >/dev/null  # before set -u, which setup.bash isn't written for
set -u

base=$(basename "$(dirname "$model")")  # e.g. 2026-11-10x128
data=data/${base:0:7}                     # the month it was trained on
mkdir -p "$run"

echo "== ladder watcher on $run $(date)"
python -m chess_policy_value.match --watch "$run" --openings "$data" --games "${LADDER_GAMES:-1000}" \
    --workers "${LADDER_WORKERS:-8}" --pgn >> "$run/ladder.log" 2>&1 &
ladder=$!

resume=()
[ -f "$run/last.pt" ] && resume=(--resume)
echo "== rl.py from $model $(date)"
if ! python -m chess_policy_value.rl "$model" --openings "$data" --run "$run" "${resume[@]}" "$@"; then
    echo "== rl.py failed $(date); stopping the ladder watcher"
    kill "$ladder"
    exit 1
fi
echo "== training done $(date); waiting for the ladder"
wait "$ladder"
echo "== done $(date)"
