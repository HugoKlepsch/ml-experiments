#!/usr/bin/env bash
# Self-play reinforcement learning: generations of the network playing itself,
# each fine-tuned on its own recent games. Meant for fatman, started detached
# from the experiment directory with a checkpoint, a node count, a number of
# generations and games per generation:
#
#     setsid nohup ./selfplay_run.sh runs/2026-11-10x128/model-00601.7M.pt 400 4 12000 \
#         > runs/2026-11-10x128-sp400.log 2>&1 < /dev/null &
#
# Generation g (g = 1, 2, ...):
# 1. selfplay.py play: the previous generation's network (the checkpoint itself
#    for g = 1) plays <games> games against itself at <nodes> nodes a move, into
#    data/<run>-sp<nodes>/games-<g>
# 2. fine-tune that network on the games of the last two generations, one epoch
#    at a peak learning rate of $LR (default 1e-4, as in the reanalyse pilot):
#    the policy toward the search's visit shares, the value toward who won, in
#    runs/<run>-sp<nodes>/gen-<g>
# 3. score it on reanalyse.py's held-out human positions if they exist (human
#    move match, agreement with the first network's search, value accuracy on
#    human results) into runs/<run>-sp<nodes>/human-eval.jsonl
# 4. the Stockfish ladder, 1,000 games a level, in matches-eval.jsonl
# 5. a duel against the starting checkpoint, both searching <nodes> nodes a
#    move, 400 games, in duels.jsonl
#
# Every step is skipped if its output exists, so running it again resumes, and
# running it with more generations continues the run from its last network
# (still dueling the starting checkpoint). LR applies only to fine-tunes that
# haven't run yet, so a continuation can change it:
#
#     LR=3e-4 setsid nohup ./selfplay_run.sh runs/2026-11-10x128/model-00601.7M.pt 400 8 12000 \
#         >> runs/2026-11-10x128-sp400.log 2>&1 < /dev/null &
#
# Extra arguments go to selfplay.py play (e.g. --sample-plies 30).
# LADDER_GAMES and DUEL_GAMES change the evaluation's size, for a quick trial.
set -eo pipefail
model=$1 nodes=$2 generations=$3 games=$4
shift 4
cd "$(dirname "$0")"
source ../../setup.bash >/dev/null  # before set -u, which setup.bash isn't written for
set -u

base=$(basename "$(dirname "$model")")  # e.g. 2026-11-10x128
data=data/${base:0:7}                     # the month it was trained on
name=$base-sp$nodes
human=data/$base-re$nodes                 # reanalyse.py's output, if the pilot ran
window=2
ladder_games=${LADDER_GAMES:-1000}
duel_games=${DUEL_GAMES:-400}
lr=${LR:-1e-4}
mkdir -p "runs/$name"

final() { ls "$1"/model-*.pt | sort | tail -1; }
if [ -d "$human" ] && ! grep -qs "\"$model\"" "runs/$name/human-eval.jsonl"; then
    python -m chess_policy_value.selfplay score "$model" --data "$human" --log "runs/$name/human-eval.jsonl"
fi

net=$model
for ((g = 1; g <= generations; g++)); do
    gen=$(printf "%02d" "$g")
    games_dir=data/$name/games-$gen
    run=runs/$name/gen-$gen

    if [ ! -f "$games_dir/summary.json" ]; then
        echo "== self-play $gen with $net $(date)"
        python -m chess_policy_value.selfplay play "$net" --openings "$data" --out "$games_dir" \
            --games "$games" --nodes "$nodes" --seed "$g" "$@"
    fi

    if [ ! -f "$run/done.json" ]; then
        echo "== fine-tune $gen at $lr $(date)"
        dirs=()
        for ((w = g - window + 1; w <= g; w++)); do
            if ((w >= 1)); then dirs+=("data/$name/games-$(printf "%02d" "$w")"); fi
        done
        resume=()
        [ -f "$run/last.pt" ] && resume=(--resume)
        python -m chess_policy_value.train --data "${dirs[@]}" --run "$run" --init "$net" --target search \
            --epochs 1 --lr "$lr" --warmup 200 --pool-shards 64 --compile "${resume[@]}"
    fi
    net=$(final "$run")

    if [ -d "$human" ] && ! grep -qs "\"$net\"" "runs/$name/human-eval.jsonl"; then
        python -m chess_policy_value.selfplay score "$net" --data "$human" --log "runs/$name/human-eval.jsonl"
    fi
    if [ ! -f "$run/matches-eval.jsonl" ]; then
        echo "== ladder $gen $(date)"
        python -m chess_policy_value.match "$net" --openings "$data" --games "$ladder_games" --log matches-eval.jsonl --pgn
    fi
    if [ ! -f "$run/duels.jsonl" ]; then
        echo "== duel $gen $(date)"
        python -m chess_policy_value.duel "$net" "$model" --openings "$data" --nodes "$nodes" --games "$duel_games" --pgn
    fi
done
echo "== done $(date)"
