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

For November 2026, 4.45% of the month's 95.1M games passed the filter: 4.23M
games, 72 positions each, 301M positions to train on and 3.1M held out.

## Running it

On fatman, from this directory:

```bash
setsid nohup ./run_month.sh 2026-11 > runs/2026-11.log 2>&1 < /dev/null &
```

That downloads the month, preprocesses it, trains for two epochs into
`runs/2026-11-10x128/`, and starts the Stockfish matches alongside. Run it again
after an interruption and it carries on where it stopped. Extra arguments go to
`train.py`, and the run directory is named after the network's size, so
`./run_month.sh 2026-11 --blocks 20 --channels 256` trains into
`runs/2026-11-20x256/`. The steps also run on their own:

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
  1320, 1500, 1700 and 1900 (`UCI_LimitStrength`), from 50 openings taken after
  four moves of held-out games, each played with both colours. The network plays
  its policy's top legal move. A maximum-likelihood rating fits all levels at
  once. Keep the levels (`--elos`) near the network's strength: far from it they
  disagree with each other (see Results). Stockfish calibrates its levels
  against an engine rating list at a longer time control, so the rating compares
  checkpoints with each other; it isn't a Lichess rating. `--pgn` saves the
  games too, and `--log` writes to another file, for re-scoring a finished run.

## Playing on Lichess

[`lichess_bot/`](lichess_bot/) plays any checkpoint on Lichess through a BOT
account, either as the policy alone (as the matches here measure it) or with a
tree search on top, and has a dashboard for choosing checkpoints, sending and
answering challenges and keeping score. Lichess has no matchmaking for bots, so
it can also challenge bots picked from the online list, or random ones whenever
it is idle. Its README covers setting up the account.

## Reanalyse: training on our own search

The network copies human moves; the bot's search plays better than its policy
alone. Reanalyse runs that search again over stored positions and trains the
policy toward the share of visits each move got, so the network learns to see in
one look what the search finds: one round of the loop AlphaZero repeats, without
playing new games.

```bash
# Is a node count worth it? Search vs policy vs human vs Stockfish on held-out positions.
python -m chess_policy_value.reanalyse probe runs/2026-11-10x128/model-00601.7M.pt --data data/2026-11
# The pilot: reanalyse 5M positions, three fine-tunes (human / search / mix targets), ladder and duels.
setsid nohup ./reanalyse_pilot.sh runs/2026-11-10x128/model-00601.7M.pt 400 \
    > runs/2026-11-10x128-re400.log 2>&1 < /dev/null &
```

The three fine-tunes see the same positions for the same steps and differ only
in the policy target; the one on human moves is the control for "it just trained
longer". `matches-pilot.jsonl` in each run directory has its Stockfish ladder
(1,000 games a level), and `duels.jsonl` its games against the starting
checkpoint with both sides searching (`duel.py`), which is what the bot plays.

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

### November 2026, 10 blocks × 128 channels

Trained on 2026-12-12 on fatman: two passes over the month's 301M positions in
8 hours, at 21,300 positions a second.

**Predicting the human's move.** How often the policy's top move is the move
played, in held-out games, by move number:

| positions trained | all | 1–10 | 11–20 | 21–30 | 31–40 | 41–60 | 61+ |
|---|---|---|---|---|---|---|---|
| 25M | 49.3% | 52.2% | 47.5% | 46.8% | 48.3% | 51.9% | 52.1% |
| 100M | 52.7% | 53.9% | 51.0% | 51.1% | 52.8% | 55.9% | 56.4% |
| 200M | 53.8% | 54.3% | 52.3% | 52.6% | 54.2% | 57.4% | 57.4% |
| 300M | 54.5% | 54.8% | 53.0% | 53.5% | 55.2% | 58.0% | 58.2% |
| 400M | 55.4% | 55.3% | 53.8% | 54.6% | 56.2% | 59.1% | 58.9% |
| 500M | 56.1% | 55.8% | 54.5% | 55.4% | 57.1% | 60.0% | 59.8% |
| 602M (end) | 56.4% | 56.0% | 54.8% | 55.8% | 57.5% | 60.3% | 60.2% |

- **The openings question.** Early on, the opening was the easiest stretch to
  predict: 5.4 points better than moves 21–30. By the end the gap was 0.2
  points. The network learned the well-trodden openings first and the
  middlegame later, but it did learn it. Moves 11–20, just out of the opening,
  ended as the hardest. Move number is only a rough stand-in for unfamiliar
  territory, though: endgames score highest because they have fewer sensible
  moves, not because they are familiar. A sharper test would split held-out
  positions by whether they occur in the training data at all.
- **No overfitting.** Training and held-out loss ended level (1.295 against
  1.300), so two passes over one month didn't memorise it. A bigger network
  has room to learn more from the same data.
- **Value head.** Win/draw/loss for the side to move went from 59.0% to 61.5%
  correct: 50% in moves 1–10, where the result is far off, and 82% after
  move 60.

**Playing strength against Stockfish.** Scores against each `UCI_Elo` level,
100 games each, and the rating that fits all four (± its 95% interval):

| positions trained | rating | vs 1320 | vs 1500 | vs 1700 | vs 1900 |
|---|---|---|---|---|---|
| 25M | 1383 ± 43 | 53% | 32% | 16% | 11% |
| 50M | 1521 ± 40 | 68% | 51% | 29% | 18% |
| 100M | 1529 ± 40 | 76% | 44% | 29% | 20% |
| 200M | 1587 ± 40 | 76% | 60% | 33% | 25% |
| 300M | 1594 ± 40 | 85% | 56% | 37% | 19% |
| 400M | 1605 ± 40 | 78% | 58% | 43% | 22% |
| 500M | 1636 ± 40 | 80% | 59% | 46% | 29% |
| 602M (end) | 1653 ± 40 | 85% | 67% | 40% | 29% |

Strength rose fastest in the first 50M positions, then slowly; the last seven
checkpoints average 1644. Differences of 40 or so between neighbouring
checkpoints are noise.

- **Only near levels count.** For the final checkpoint, the levels 1320, 1500
  and 1700 each imply about 1620 on their own, 1900 implies 1740, and in a
  separate set of games 2200 implied 1950 and 2600 implied 2160. Stockfish
  weakens itself by now and then picking a clearly worse move at random, and the
  network wins some of those games against levels far above it. The Elo
  formula doesn't describe that, so the ladder sits close to the network.
- **The first scoring was wrong.** The run's matches originally used
  python-chess's `claim_draw=True`, which ends a game as soon as the side to
  move *could* repeat a position a third time. Stockfish, winning, would never
  do that, but the game was drawn anyway: none of the "threefold" draws in a
  200-game check had actually repeated. That set (levels 1400–2600) rated the
  final checkpoint 1849. Draws are now called only once they happen, and the
  table above is the re-scored `matches-ladder.jsonl`.

**Where it breaks.** Across the 10,000 ladder games, the network stalemated
Stockfish 289 times while ahead on material, throwing away about 6% of the
games it should have won. It plays the policy's top move without looking
ahead, and its training games rarely show how to finish off a won endgame:
most likely because the losing side usually resigns instead of playing on to
mate. A search on top fixes this kind of mistake. The Lichess bot's search
mode scores stalemate by the rules, and against the policy alone it won 39
games of 40 and drew the other (see [`lichess_bot/`](lichess_bot/)).
