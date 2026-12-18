#!/usr/bin/env bash
# Does a bigger network learn more from the same self-play games? Fine-tune
# another checkpoint (e.g. 2026-11-20x256's final) on games a self-play run
# already played, with selfplay_lr_sweep.sh, and rate it the same way. Meant for
# fatman, started detached from the experiment directory with the checkpoint,
# the self-play run's name, its number of generations and, optionally,
# reanalyse.py's held-out human positions:
#
#     setsid nohup ./selfplay_transfer.sh runs/2026-11-20x256/model-00601.7M.pt \
#         2026-11-10x128-sp400 8 data/2026-11-10x128-re400 \
#         > runs/2026-11-20x256-from-sp400.log 2>&1 < /dev/null &
#
# Two fine-tunes, each one pass at a peak learning rate of $LR (default 3e-4),
# in runs/<checkpoint's run>-from-<self-play run>/:
# - games-01: the first generation's games only, the same games the self-play
#   run's own generation 1 learned from, so the two networks' gains compare
# - games-01-<n>: every generation's games, one pass, as a network switching
#   size partway through a self-play run would be trained
# Steps, each skipped if its output exists, so running it again resumes:
# 1. the checkpoint itself on the Stockfish ladder, 1,000 games a level, in its
#    own directory's matches-eval.jsonl, as the baseline
# 2. both fine-tunes, scores on the human positions and ladders
# 3. both duels against the checkpoint, both sides searching as many nodes as
#    the self-play games did, 400 games each: for a 20 x 256 about 5 hours each
# LADDER_GAMES and DUEL_GAMES change the evaluation's size, for a quick trial.
set -eo pipefail
model=$1 selfplay=$2 generations=$3 human=${4:-}
cd "$(dirname "$0")"
source ../../setup.bash >/dev/null  # before set -u, which setup.bash isn't written for
set -u

base=$(basename "$(dirname "$model")")  # e.g. 2026-11-20x256
data=data/${base:0:7}                     # the month it was trained on, for openings
nodes=${selfplay##*-sp}                   # e.g. 400
out=runs/$base-from-$selfplay
export ARMS=${LR:-3e-4}:1
all=$(for ((g = 1; g <= generations; g++)); do printf "data/$selfplay/games-%02d," "$g"; done)
last=$(printf "%02d" "$generations")

if ! grep -qs "\"$(basename "$model")\"" "$(dirname "$model")/matches-eval.jsonl"; then
    echo "== ladder $model $(date)"
    python -m chess_policy_value.match "$model" --openings "$data" --games "${LADDER_GAMES:-1000}" \
        --log matches-eval.jsonl --pgn
fi

sweep() { ./selfplay_lr_sweep.sh "$model" "$1" "$2" "$nodes" "$human"; }
DUEL_GAMES=0 sweep "data/$selfplay/games-01" "$out/games-01"
DUEL_GAMES=0 sweep "${all%,}" "$out/games-01-$last"
sweep "data/$selfplay/games-01" "$out/games-01"
sweep "${all%,}" "$out/games-01-$last"
echo "== transfer done $(date)"
