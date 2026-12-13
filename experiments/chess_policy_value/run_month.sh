#!/usr/bin/env bash
# Download one month of Lichess games, preprocess it, and train on it, with
# Stockfish matches scoring each checkpoint alongside. Meant for fatman, started
# detached from the experiment directory:
#
#     setsid nohup ./run_month.sh 2026-11 > runs/2026-11.log 2>&1 < /dev/null &
#
# Every step is skipped or resumed if it already happened, so running it again
# after an interruption picks up where it stopped. Extra arguments go to
# train.py (e.g. --epochs 1). The run directory is named after the network's
# size, so a different size starts its own run instead of resuming another:
#
#     setsid nohup ./run_month.sh 2026-11 --blocks 20 --channels 256 \
#         > runs/2026-11-20x256.log 2>&1 < /dev/null &
set -eo pipefail
month=$1
shift
cd "$(dirname "$0")"
source ../../setup.bash >/dev/null  # before set -u, which setup.bash isn't written for
set -u

name=lichess_db_standard_rated_$month.pgn.zst
url=https://database.lichess.org/standard/$name
zst=data/$name
data=data/$month
# The size, read from the arguments train.py gets; 10 x 128 is its default.
blocks=10 channels=128
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case ${args[i]} in
        --blocks) blocks=${args[i + 1]} ;;
        --blocks=*) blocks=${args[i]#*=} ;;
        --channels) channels=${args[i + 1]} ;;
        --channels=*) channels=${args[i]#*=} ;;
    esac
done
run=runs/$month-${blocks}x$channels
mkdir -p data runs

# Wait for a download someone else started, then finish it if it's short.
while pgrep -f "^curl .*$name" >/dev/null; do sleep 60; done
expected=$(curl -fsIL "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }')
have=$(stat -c %s "$zst" 2>/dev/null || echo 0)
if [ "$have" != "$expected" ]; then
    curl -fL -C - -o "$zst" "$url"
    have=$(stat -c %s "$zst")
fi
if [ "$have" != "$expected" ]; then
    echo "download incomplete: $have of $expected bytes" >&2
    exit 1
fi

if [ ! -f "$data/summary.json" ]; then
    python -m chess_policy_value.preprocess "$zst" --out "$data"
fi

if command -v stockfish >/dev/null; then
    setsid nohup python -m chess_policy_value.match --watch "$run" --openings "$data" --pgn \
        > "$run-matches.log" 2>&1 < /dev/null &
else
    echo "stockfish isn't installed: start the matches later with" >&2
    echo "  python -m chess_policy_value.match --watch $run --openings $data" >&2
fi

resume=()
if [ -f "$run/last.pt" ]; then
    resume=(--resume)
fi
python -m chess_policy_value.train --data "$data" --run "$run" --compile "${resume[@]}" "$@"
