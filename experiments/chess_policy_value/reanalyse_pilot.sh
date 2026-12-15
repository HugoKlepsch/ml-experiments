#!/usr/bin/env bash
# The reanalyse pilot: does fine-tuning on our own search's choices beat
# fine-tuning on the human's moves? Meant for fatman, started detached from the
# experiment directory with a checkpoint and a node count:
#
#     setsid nohup ./reanalyse_pilot.sh runs/2026-11-10x128/model-00601.7M.pt 400 \
#         > runs/2026-11-10x128-re400.log 2>&1 < /dev/null &
#
# 1. reanalyse.py run: search 5M training and 100k held-out positions at <nodes>
#    nodes each (extra arguments go here, e.g. --train-positions 3000000)
# 2. three one-epoch fine-tunes of the checkpoint on those positions, the same
#    steps and learning rate, differing only in the policy target: the human's
#    move (the control), the search's shares, or half each
# 3. the Stockfish ladder for the checkpoint and the three, 1,000 games a level,
#    in matches-pilot.jsonl in each run directory
# 4. each fine-tune against the checkpoint, both searching <nodes> nodes a move,
#    400 games, in duels.jsonl in the fine-tune's run directory
#
# Every step is skipped if its output exists, so running it again resumes.
set -eo pipefail
model=$1 nodes=$2
shift 2
cd "$(dirname "$0")"
source ../../setup.bash >/dev/null  # before set -u, which setup.bash isn't written for
set -u

base=$(basename "$(dirname "$model")")  # e.g. 2026-11-10x128
data=data/${base:0:7}                     # the month it was trained on
re=data/$base-re$nodes
arms=(human search mix)

echo "== reanalyse $(date)"
[ -f "$re/summary.json" ] || python -m chess_policy_value.reanalyse run "$model" --data "$data" --out "$re" --nodes "$nodes" "$@"

for arm in "${arms[@]}"; do
    run=runs/$base-re$nodes-$arm
    [ -f "$run/done.json" ] && continue
    echo "== fine-tune $arm $(date)"
    resume=()
    [ -f "$run/last.pt" ] && resume=(--resume)
    python -m chess_policy_value.train --data "$re" --run "$run" --init "$model" --target "$arm" \
        --epochs 1 --lr 1e-4 --warmup 200 --pool-shards 64 --compile "${resume[@]}"
done

final() { ls "$1"/model-*.pt | sort | tail -1; }
for m in "$model" $(for arm in "${arms[@]}"; do final "runs/$base-re$nodes-$arm"; done); do
    [ -f "$(dirname "$m")/matches-pilot.jsonl" ] && continue
    echo "== ladder $m $(date)"
    python -m chess_policy_value.match "$m" --openings "$data" --games 1000 --log matches-pilot.jsonl --pgn
done

for arm in "${arms[@]}"; do
    run=runs/$base-re$nodes-$arm
    [ -f "$run/duels.jsonl" ] && continue
    echo "== duel $arm $(date)"
    python -m chess_policy_value.duel "$(final "$run")" "$model" --openings "$data" --nodes "$nodes" --games 400 --pgn
done
echo "== done $(date)"
