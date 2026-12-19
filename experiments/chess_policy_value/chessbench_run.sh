#!/usr/bin/env bash
# Stockfish as teacher: fine-tune trained networks on ChessBench's best moves
# (chessbench.py's shards in data/chessbench-bc), policy only, and rate each on
# the Stockfish ladder. Meant for fatman, started detached from the experiment
# directory once the shards exist:
#
#     setsid nohup ./chessbench_run.sh > runs/chessbench.log 2>&1 < /dev/null &
#
# Arms, "<checkpoint>:<peak learning rate>:<millions of positions>", run in
# order from $ARMS. A rate of "best" takes the rate of whichever earlier arm
# rated highest on the ladder, so a small network can pick the rate for a big
# one. Each arm goes in runs/chessbench/<checkpoint's run>-lr<rate>-<n>M: two
# levels under runs/, so the Lichess bot, which lists runs/<run>/model-*.pt,
# doesn't switch to these networks by itself.
#
# DATA and OUT change the shard and output directories, LADDER_GAMES the
# ladder's size, for a quick trial.
#
# Steps, each skipped if its output exists, so running it again resumes:
# 1. fine-tune: one pass over <n>M positions drawn from the shards,
#    --value-weight 0 since they have no game results
# 2. score the starting checkpoints and each fine-tune on ChessBench's 62,560
#    test positions (policy_accuracy = agreement with Stockfish) and on held-out
#    human positions, in runs/chessbench/{stockfish,human}-eval.jsonl
# 3. the ladder, 1,000 games a level, in the arm's matches-eval.jsonl; the
#    starting checkpoints already have theirs
set -eo pipefail
cd "$(dirname "$0")"
source ../../setup.bash >/dev/null  # before set -u, which setup.bash isn't written for
set -u

data=${DATA:-data/chessbench-bc}
human=data/2026-11-10x128-re400
out=${OUT:-runs/chessbench}
read -ra arms <<< "${ARMS:-runs/2026-11-10x128/model-00601.7M.pt:3e-4:100 runs/2026-11-10x128/model-00601.7M.pt:1e-3:100 runs/2026-11-20x256/model-00601.7M.pt:best:100}"
ladder_games=${LADDER_GAMES:-1000}
mkdir -p "$out"

final() { ls "$1"/model-*.pt | sort | tail -1; }
rating() { python -c "import json, sys; print(round(json.loads(open(sys.argv[1]).readlines()[-1])['rating']))" "$1"; }
scored() { grep -qs "\"model\": \"$1\"" "$2"; }

train_rows=$(python -c "
import sys
from chess_policy_value.data import count_rows, shard_paths
print(count_rows(shard_paths(sys.argv[1], 'train')))" "$data")
echo "== $train_rows training positions in $data $(date)"

done_runs=()
for arm in "${arms[@]}"; do
    IFS=: read -r model lr millions <<< "$arm"
    if [ "$lr" = best ]; then
        best=-1
        for run in "${done_runs[@]}"; do
            r=$(rating "$run/matches-eval.jsonl")
            if ((r > best)); then best=$r; lr=${run##*-lr}; lr=${lr%-*}; fi
        done
        [ "$lr" = best ] && { echo "no earlier arm to take a learning rate from"; exit 1; }
    fi
    run=$out/$(basename "$(dirname "$model")")-lr$lr-${millions}M

    if [ ! -f "$run/done.json" ]; then
        echo "== fine-tune $run $(date)"
        resume=()
        [ -f "$run/last.pt" ] && resume=(--resume)
        epochs=$(python -c "import sys; print(float(sys.argv[1]) * 1e6 / int(sys.argv[2]))" "$millions" "$train_rows")
        python -m chess_policy_value.train --data "$data" --run "$run" --init "$model" --value-weight 0 \
            --epochs "$epochs" --lr "$lr" --compile "${resume[@]}"
    fi

    for net in "$model" "$(final "$run")"; do
        scored "$net" "$out/stockfish-eval.jsonl" ||
            python -m chess_policy_value.selfplay score "$net" --data "$data" --log "$out/stockfish-eval.jsonl"
        scored "$net" "$out/human-eval.jsonl" ||
            python -m chess_policy_value.selfplay score "$net" --data "$human" --log "$out/human-eval.jsonl"
    done

    if ((ladder_games > 0)) && [ ! -f "$run/matches-eval.jsonl" ]; then
        echo "== ladder $run $(date)"
        python -m chess_policy_value.match "$(final "$run")" --openings data/2026-11 --games "$ladder_games" \
            --log matches-eval.jsonl --pgn
    fi
    done_runs+=("$run")
done
echo "== done $(date)"
