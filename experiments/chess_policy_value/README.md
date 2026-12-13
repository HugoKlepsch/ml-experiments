# chess_policy_value

Can a small network learn to play chess by imitating strong humans, with no
search at all? And does it get worse once a game leaves the well-trodden
openings, where its training data thins out?

## The network

One ResNet trunk shared by two heads, the AlphaZero / Leela layout trained
supervised instead of by self-play:

- **Input:** the board from the side to move's point of view (Black's positions
  are flipped and the colours swapped), as 19 planes of 8×8: one per piece kind
  and side, four for castling rights, one for the en passant square, one for the
  fifty-move counter and one of all ones.
- **Trunk:** 10 residual blocks of 128 channels, 3×3 convolutions (about 3M
  parameters).
- **Policy head:** scores all 4,168 moves of a fixed list (from-square ×
  to-square, plus 72 underpromotions). Trained with cross-entropy against the
  move the human played. Illegal moves are masked out only when playing. The
  head's final linear layer holds 8.5M of the network's 11.8M parameters.
- **Value head:** win / draw / loss for the side to move, trained with
  cross-entropy against how the game ended.

## Data

[Lichess's open database](https://database.lichess.org/), one month at a time.
`preprocess.py` keeps games where both players are rated 2000+, the time control
is blitz or slower (base + 40 × increment ≥ 180 s), and the game ended on the
board. Time forfeits, bots and games from set-up positions are dropped. Every
position becomes one row of 74 bytes in `.npz` shards. Games are split 99 / 1
into train and test by a hash of their Lichess id, so no game is on both sides.

For November 2026, 4.65% of games pass the filter, measured on the month's
first 2M games: about 4.4M games, 72 positions each, 318M positions in all.

## Running it

On fatman, from this directory:

```bash
setsid nohup ./run_month.sh 2026-11 > runs/2026-11.log 2>&1 < /dev/null &
```

That downloads the month, preprocesses it, trains for two epochs into
`runs/2026-11-10x128/`, and starts the Stockfish matches alongside. Run it again
after an interruption and it carries on where it stopped. The steps also run on
their own:

```bash
python -m chess_policy_value.preprocess data/lichess_db_standard_rated_2026-11.pgn.zst --out data/2026-11
python -m chess_policy_value.train --data data/2026-11 --run runs/2026-11-10x128 --compile
python -m chess_policy_value.match --watch runs/2026-11-10x128 --openings data/2026-11
python -m chess_policy_value.bench --batch 1024 --compile          # training speed on this machine
```

The matches need `stockfish` on PATH, and preprocessing needs `zstd`.

What a run writes:

- `train.jsonl`: training losses, accuracy and speed every 500 steps.
- `eval.jsonl`: every 25M positions, held-out losses and accuracies, overall and
  by move number (1–10, 11–20, …). This is the test of the openings question.
- `model-NNNNN.NM.pt`: the weights at each evaluation; `last.pt` adds the
  optimizer state for `--resume`.
- `matches.jsonl`: for each checkpoint, 100 games against Stockfish at each of
  1400, 1800, 2200 and 2600 (`UCI_LimitStrength`), from 50 openings taken after
  four moves of held-out games, each played with both colours. The network plays
  its policy's top legal move. A maximum-likelihood rating fits all levels at
  once. Stockfish calibrates those levels against an engine rating list at a
  longer time control, so the rating compares checkpoints of this run with each
  other; it isn't a Lichess rating.

## Playing on Lichess

[`lichess_bot/`](lichess_bot/) plays any checkpoint on Lichess through a BOT
account, either as the policy alone (as the matches here measure it) or with a
tree search on top, and has a dashboard for choosing checkpoints, sending and
answering challenges and keeping score. Lichess has no matchmaking for bots, so
it can also challenge bots picked from the online list, or random ones whenever
it is idle. Its README covers setting up the account.

## Speed and size on fatman

Measured on 2026-12-12 (RTX 2080, Ryzen 7 7700X):

| step | rate |
|---|---|
| training, batch 1024, `--compile` | 21,400 positions/s (77M/hour), 1.4 GB of GPU memory |
| training, batch 1024, not compiled | 15,600 positions/s |
| preprocessing, filtered | 154k games/s scanned (one month in ~10 min) |
| preprocessing, unfiltered | 9,500 games/s replayed, limited by the 15 worker processes |
| download from database.lichess.org | ~3 MB/s, about 3 hours a month |

What that means for larger datasets, assuming the same 4.65% pass rate
throughout, which older months probably don't have:

| data | positions | shards on disk | download | preprocess | training |
|---|---|---|---|---|---|
| Nov 2026, filtered (this run) | 0.32B | 23 GB | 3 h | 10 min | 8 h for 2 epochs |
| last 12 months, filtered | 3.7B | 270 GB | 33 h | 2 h | 2 days per epoch |
| all time, filtered | 28B | 2.1 TB | 10 days | 15 h | 15 days per epoch |
| Nov 2026, unfiltered | 6.3B | 460 GB | 3 h | 3 h | 3.4 days per epoch |
| all time, unfiltered | 555B | 41 TB | 10 days | 10 days | 300 days per epoch |

fatman has about 600 GB free, so anything past twelve filtered months would have
to stream months through and delete them. More data also only pays while the
network is big enough to use it: if held-out loss is still falling at the end of
the one-month run, more months should help; if it has flattened, a bigger trunk
comes first, and that is slower per position.

## Results

The November 2026 run started on 2026-12-12; results will go here.
