#!/usr/bin/env bash
# Learning-rate sweep for self-play's fine-tune: fine-tune one checkpoint on one
# generation's self-play games at several learning rates and numbers of passes,
# then rate each the way selfplay_run.sh rates a generation. Meant for fatman,
# started detached from the experiment directory with the checkpoint, the games
# (one directory, or several separated by commas), an output directory, the
# node count the games were played at and, optionally, reanalyse.py's held-out
# human positions:
#
#     setsid nohup ./selfplay_lr_sweep.sh runs/2026-11-10x128/model-00601.7M.pt \
#         data/2026-11-10x128-sp400/games-01 runs/2026-11-10x128-sp400/lr-sweep 400 \
#         data/2026-11-10x128-re400 > runs/2026-11-10x128-sp400/lr-sweep.log 2>&1 < /dev/null &
#
# Each arm, "<peak learning rate>:<passes>", goes in <out>/lr<rate>-x<passes>.
# The default arms are 3e-4:1, 1e-3:1 and 1e-3:3; selfplay_run.sh's own
# fine-tune is 1e-4:1. Every arm uses the same seed, so all see the same
# positions in the same order and differ only in how hard they learn from them.
#
# Steps, each skipped if its output exists, so running it again resumes:
# 1. fine-tune every arm (a few minutes each)
# 2. score each on the held-out human positions, if given, into <out>/human-eval.jsonl
# 3. the Stockfish ladder for each arm, 1,000 games a level, in matches-eval.jsonl
# 4. a duel of each arm against the checkpoint, both searching <nodes> nodes a
#    move, 400 games, in duels.jsonl
# The ladders all run before the duels, so the cheaper results come in first.
# ARMS, LADDER_GAMES and DUEL_GAMES change the defaults, for a quick trial;
# LADDER_GAMES=0 or DUEL_GAMES=0 skips that step, so running the script again
# without it adds it later.
#
# The checkpoint needn't be the one that played the games: fine-tuning
# 2026-11-20x256's final checkpoint on the 10 x 128's self-play games tests
# whether the bigger network learns more from the same games.
set -eo pipefail
model=$1 out=$3 nodes=$4 human=${5:-}
IFS=, read -ra games <<< "$2"
cd "$(dirname "$0")"
source ../../setup.bash >/dev/null  # before set -u, which setup.bash isn't written for
set -u

base=$(basename "$(dirname "$model")")  # e.g. 2026-11-10x128
data=data/${base:0:7}                     # the month it was trained on, for openings
read -ra arms <<< "${ARMS:-3e-4:1 1e-3:1 1e-3:3}"
ladder_games=${LADDER_GAMES:-1000}
duel_games=${DUEL_GAMES:-400}
mkdir -p "$out"

final() { ls "$1"/model-*.pt | sort | tail -1; }
arm_dir() { echo "$out/lr${1%%:*}-x${1##*:}"; }

for arm in "${arms[@]}"; do
    run=$(arm_dir "$arm")
    if [ ! -f "$run/done.json" ]; then
        echo "== fine-tune ${arm%%:*} x${arm##*:} $(date)"
        resume=()
        [ -f "$run/last.pt" ] && resume=(--resume)
        python -m chess_policy_value.train --data "${games[@]}" --run "$run" --init "$model" --target search \
            --epochs "${arm##*:}" --lr "${arm%%:*}" --warmup 200 --pool-shards 64 --compile "${resume[@]}"
    fi
done

if [ -n "$human" ]; then
    for net in "$model" $(for arm in "${arms[@]}"; do final "$(arm_dir "$arm")"; done); do
        if ! grep -qs "\"$net\"" "$out/human-eval.jsonl"; then
            python -m chess_policy_value.selfplay score "$net" --data "$human" --log "$out/human-eval.jsonl"
        fi
    done
fi

for arm in "${arms[@]}"; do
    run=$(arm_dir "$arm")
    if ((ladder_games > 0)) && [ ! -f "$run/matches-eval.jsonl" ]; then
        echo "== ladder ${arm%%:*} x${arm##*:} $(date)"
        python -m chess_policy_value.match "$(final "$run")" --openings "$data" --games "$ladder_games" \
            --log matches-eval.jsonl --pgn
    fi
done

for arm in "${arms[@]}"; do
    run=$(arm_dir "$arm")
    if ((duel_games > 0)) && [ ! -f "$run/duels.jsonl" ]; then
        echo "== duel ${arm%%:*} x${arm##*:} $(date)"
        python -m chess_policy_value.duel "$(final "$run")" "$model" --openings "$data" --nodes "$nodes" \
            --games "$duel_games" --pgn
    fi
done
echo "== done $(date)"
