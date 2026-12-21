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
position becomes one row of 77 bytes in compressed `.npz` shards, which take
about 9 bytes a position on disk: rows of one game sit together and differ by
one move. Shards written before 2026-12-19 were uncompressed;
`python -m chess_policy_value.recompress <dirs>` rewrites them in place. Games are split 99 / 1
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
  `--avoid-draws` stops the network, when two pawns or more ahead, from
  repeating a position or stalemating (see Results).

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

## Self-play: learning from its own games

Reanalyse searches human positions once. Self-play is the loop AlphaZero runs:
the network plays itself, searching every move, and is fine-tuned on those
games, the policy toward the search's visit shares and the value head toward
who won; the new network then plays the next generation of games. It starts
from our human-trained network, not from random weights.

```bash
# 4 generations of 12,000 games at 400 nodes a move, each scored on the ladder and against the start.
setsid nohup ./selfplay_run.sh runs/2026-11-10x128/model-00601.7M.pt 400 4 12000 \
    > runs/2026-11-10x128-sp400.log 2>&1 < /dev/null &
```

Games start from positions after 8 half-moves of human training games, the
first 20 half-moves of self-play are drawn in proportion to the search's
visits, and the root's priors get Dirichlet noise (alpha 0.3, 25%), so games
don't repeat. Each generation fine-tunes on the last two generations' games
with the reanalyse pilot's settings (one epoch, learning rate 1e-4). The games
are in `data/<run>-sp<nodes>/games-<g>/` (`games.pgn`, `summary.json`), and
each generation's network in `runs/<run>-sp<nodes>/gen-<g>/` with its ladder
(`matches-eval.jsonl`) and its duel against the starting checkpoint
(`duels.jsonl`); `human-eval.jsonl` scores every generation on the reanalysed
human positions.

The fine-tune takes a minute while a generation's games take hours, so each
batch of games might be worth learning from harder. `selfplay_lr_sweep.sh`
fine-tunes the starting checkpoint on one generation's games at other learning
rates and numbers of passes (3e-4 once, 1e-3 once, 1e-3 three times), with the
same seed, and rates each arm on the ladder and against the start:

```bash
setsid nohup ./selfplay_lr_sweep.sh runs/2026-11-10x128/model-00601.7M.pt \
    data/2026-11-10x128-sp400/games-01 runs/2026-11-10x128-sp400/lr-sweep 400 \
    data/2026-11-10x128-re400 > runs/2026-11-10x128-sp400/lr-sweep.log 2>&1 < /dev/null &
```

A bigger network costs about six times as much per position, so its own
self-play would take a day a generation. `selfplay_transfer.sh` asks first
whether it learns more from the same games: it fine-tunes another checkpoint on
the games a self-play run already played, once on generation 1's games alone
(the 10 × 128's own generation 1 learned from exactly those) and once on every
generation's, then rates each on the ladder and against the checkpoint it
started from:

```bash
setsid nohup ./selfplay_transfer.sh runs/2026-11-20x256/model-00601.7M.pt \
    2026-11-10x128-sp400 8 data/2026-11-10x128-re400 \
    > runs/2026-11-20x256-from-sp400.log 2>&1 < /dev/null &
```

## Stockfish as teacher: ChessBench

A policy copying humans can only get as good as the humans; one copying
Stockfish has a stronger teacher. DeepMind's
[ChessBench](https://github.com/google-deepmind/searchless_chess) (data under
CC BY 4.0) has already labelled 528M positions from Lichess games of February
2023 with Stockfish 16's best move at 50 ms a position.
`chessbench.py` turns its `behavioral_cloning_data.bag` into our shards, with
Stockfish's move as the policy target. The positions carry no game result, so
`result` is `NO_RESULT`, which the value loss skips, and `train.py
--value-weight 0` trains the policy alone and leaves the value head's weights
as they were.

```bash
# 36.3 GB, from https://storage.googleapis.com/searchless_chess/data/train/behavioral_cloning_data.bag
python -m chess_policy_value.chessbench data/chessbench/train-bc/behavioral_cloning_data.bag \
    data/chessbench-bc --split train --workers 10
python -m chess_policy_value.chessbench data/chessbench/test/behavioral_cloning_data.bag \
    data/chessbench-bc --split test
setsid nohup ./chessbench_run.sh > runs/chessbench.log 2>&1 < /dev/null &
```

`chessbench_run.sh` fine-tunes the 10 × 128's final checkpoint on 100M of those
positions at peak learning rates of 3e-4 and 1e-3, then the 20 × 256's at
whichever rate rated higher, and rates each on the ladder. It also scores each
network on ChessBench's 62,560 test positions (how often its top move is
Stockfish's) and on held-out human positions. The networks go in
`runs/chessbench/`, out of the Lichess bot's sight until linked.

ChessBench also has every legal move's value for 15.3B (position, move) pairs,
which teaches more than the best move alone in DeepMind's paper, but those
records are shuffled across 2,148 files (about 1.1 TB), so using them means
downloading all of it and regrouping by position.

## Actor-critic self-play: no search

Self-play with search pays 400 network calls a move. `rl.py` plays with none:
each move is sampled from the policy, so a game costs one call a move, and the
policy learns from how the game ended. This is policy-gradient reinforcement
learning (AlphaGo's RL policy network learned this way), with the value head
as the critic. A move's credit, its advantage, is how much better the game went
than the value head expected: the changes in the value head's forecast over the
following moves, weighted 1, λ, λ², … (GAE), up to the result, less the
iteration's mean advantage. Each iteration
plays 256 games against an opponent drawn from a pool (the starting network,
recent snapshots of the learner, or the learner itself), then takes PPO steps
on the learner's positions: moves with a positive advantage become more likely,
the others less, with the change in each move's probability clipped to ±20%
per iteration. The value head learns the results. `--kl-coef` adds a penalty
on the policy's KL divergence from the starting network's, over the legal
moves, which keeps it near what it learned from people. Only the policy alone
is rated, as on the ladder; search strength isn't the goal here.

```bash
setsid nohup ./rl_run.sh runs/2026-11-10x128/model-00601.7M.pt runs/rl/2026-11-10x128-ac --games 2000000 \
    > runs/rl/2026-11-10x128-ac.log 2>&1 < /dev/null &
```

`rl_run.sh` runs `rl.py` on the GPU and `match.py --watch` on the CPU beside it,
so every checkpoint (`model-NNNNNNNg.pt`, by games played, the start first)
gets the 1,000-games-a-level ladder in the run's `matches.jsonl`. At each
checkpoint `rl.py` also plays 512 games against the starting network, both
sides playing their top move, into `duels.jsonl`: a quick check while the
ladder catches up, though at ± 24 too coarse for gains of 20 or 30 points.
`rl.duel` plays 4,000 games in about 40 seconds, which gives ± 9. `rl.jsonl` logs every iteration: the opponent and score,
losses, the policy's entropy, its KL divergence from the policy that played
(`approx_kl`) and from the starting network (`kl_to_start`), and the share of
moves whose ratio was clipped.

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
  has room to learn more from the same data, and the 20 × 256 run below did.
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

### November 2026, 20 blocks × 256 channels

The same data, schedule and seed as the run above, with only the size changed:
32.5M parameters instead of 11.8M, and 7.6 times the computation per position.
Trained 2026-12-13 to 15 on fatman: 46 hours at 3,680 positions a second.
Ladder games for every checkpoint are in the run's `matches.jsonl` and `.pgn`.

| positions trained | move match, 10 × 128 | 20 × 256 | rating, 10 × 128 | 20 × 256 |
|---|---|---|---|---|
| 25M | 49.3% | 51.1% | 1383 ± 43 | 1423 ± 42 |
| 50M | 51.2% | 53.0% | 1521 ± 40 | 1520 ± 40 |
| 100M | 52.7% | 54.3% | 1529 ± 40 | 1552 ± 40 |
| 200M | 53.8% | 55.3% | 1587 ± 40 | 1602 ± 40 |
| 300M | 54.5% | 56.1% | 1594 ± 40 | 1664 ± 40 |
| 400M | 55.4% | 56.9% | 1605 ± 40 | 1695 ± 40 |
| 500M | 56.1% | 57.6% | 1636 ± 40 | 1714 ± 41 |
| 602M (end) | 56.4% | 57.9% | 1653 ± 40 | 1708 ± 41 |

Over the last seven checkpoints, 700 games a level each:

| | rating (mean) | vs 1320 | vs 1500 | vs 1700 | vs 1900 |
|---|---|---|---|---|---|
| 10 × 128 | 1644 | 85% | 63% | 43% | 26% |
| 20 × 256 | 1732 | 90% | 75% | 48% | 39% |

Move match at the end, by move number:

| | all | 1–10 | 11–20 | 21–30 | 31–40 | 41–60 | 61+ |
|---|---|---|---|---|---|---|---|
| 10 × 128 | 56.4% | 56.0% | 54.8% | 55.8% | 57.5% | 60.3% | 60.2% |
| 20 × 256 | 57.9% | 56.6% | 56.5% | 57.9% | 59.6% | 62.4% | 62.2% |

- **A steady lead in predicting moves.** The bigger network was 1.8 points
  ahead at 25M and 1.5 to 1.6 ahead at every checkpoint from 125M to the end.
  It passed the small network's final 56.4% at 350M, with 42% of its schedule
  still to go. Held-out policy loss ended at 1.242 against 1.300.
- **The gain is past the opening.** 0.6 points in moves 1–10, 1.6 in 11–20, and
  2.0 to 2.1 from move 21 on. Both networks learn the common openings; the
  extra capacity goes to positions that come up less often.
- **The rating lead grew while the move-match lead didn't.** Over the first
  pass the bigger network averaged 46 points above the small one at the same
  checkpoint; over the second, 84 (each ± 16). Against Stockfish 1900 it won
  234 of the last 700 games to the small network's 145. One explanation, not
  yet tested: the extra moves it gets right
  are disproportionately the ones that decide games, such as not dropping a
  piece. Stockfish grading every move in both runs' saved games would show it.
- **Still no overfitting.** Training and held-out loss ended 0.003 apart, as
  close as they were for the small network, and held-out loss kept falling
  until the learning rate ran out. A month of data over two passes is not yet the limit
  at this size.
- **Value head.** 61.9% against 61.5%: the bigger trunk barely helps the
  win/draw/loss guess.
- **Checkpoint noise.** The 600.0M and 601.7M checkpoints are the same network
  for practical purposes (the learning rate had reached zero and held-out loss
  is identical), yet they rated 1757 and 1708. Compare averages of several
  checkpoints, not single ones.
- **The cost.** Playing the policy alone takes one forward pass a move, a
  small cost at either size. The bot's search pays 7.6 times as much per
  position, so it would look at about a seventh as many positions in the same
  time.

### Reanalyse pilot: 10 × 128, 400 nodes

`reanalyse_pilot.sh` on the final 10 × 128 checkpoint, 2026-12-15 to 16. The
search step searched 5.06M November positions (4.96M training, 99k held out)
at 400 nodes each: 2.0 billion nodes in 16.8 hours, 8 processes sharing the
GPU, which was the bottleneck. Each fine-tune then took 4 minutes: one epoch
over those positions at a learning rate of 1e-4.

Before spending the time, the probe searched 2,000 held-out positions and
compared moves with Stockfish at depth 16:

| | agrees with Stockfish | agrees with the human | differs from the policy |
|---|---|---|---|
| policy alone | 49.0% | 55.0% | |
| search, 100 nodes | 53.5% | 55.4% | 12% |
| search, 400 nodes | 57.8% | 54.5% | 21% |
| search, 1,600 nodes | 61.3% | 51.0% | 30% |

On the reanalysed positions the search's top move is the human's in 55.7% of
them, its top move gets 63% of the visits on average, spread over about 7
moves, and its value tracks the game's result (+0.26 on average in positions
the side to move went on to win, −0.21 in losses).

Results, all on the same 99k held-out positions; ladder 1,000 games a level
(± is the 95% interval); duels 400 games against the starting checkpoint with
both sides searching 400 nodes a move:

| | human move match | agrees with search | ladder (policy alone) | duel vs start (searching) |
|---|---|---|---|---|
| start (10 × 128 final) | 55.98% | 78.99% | 1662 ± 13 | |
| fine-tuned on human moves | 55.96% | 78.53% | 1649 ± 13 | −26 ± 26 |
| fine-tuned on search shares | 55.57% | 80.63% | **1690 ± 13** | +6 ± 25 |
| fine-tuned on half each | 55.91% | 79.79% | 1683 ± 13 | −16 ± 26 |

- **Training toward the search made the policy stronger.** Playing without
  search, the search arm rated 28 above the starting network and 41 above the
  control that saw the same positions with human targets (each difference
  ± 18). The control gained nothing, so the gain comes from the targets, not
  from more training. It shows most against the stronger levels: 48% against
  1700 and 32% against 1900, from 42% and 27%.
- **It cost almost nothing in human move match:** 0.4 points.
- **The policy moved only a little toward the search,** from 79.0% to 80.6%
  agreement, and mostly in the opening: +3.9 points in moves 1–10, +1.3 in
  11–20, +1.0 in 21–30 and nothing after move 30. Opening positions repeat
  across games, so the same targets come up many times; later ones are seen
  once. A higher learning rate or more epochs over the same targets would show
  how much further one round can go.
- **With search on both sides, no measurable gain.** +6 ± 25 against the
  starting network. A better prior should help the search a little, but the
  search already finds most of what the targets teach, and the value head,
  which the search leans on, was trained on the same game results as before.
  Smaller gains than about 25 points need more than 400 games to see.

### Self-play: 10 × 128, 400 nodes, 4 generations

`selfplay_run.sh runs/2026-11-10x128/model-00601.7M.pt 400 4 12000`,
2026-12-16 11:33 to 2026-12-17 06:14 (18 h 40 min). Each generation's network
played 12,000 games against itself at 400 nodes a move, 8 processes sharing the
GPU, in about 3 h 22 min; the fine-tune (one epoch at 1e-4 over the last two
generations' games) took 1–2 minutes, the ladder 25 and the duel 51. In all,
48,000 games and 4.88M training positions, about the reanalyse pilot's search
budget.

| generation | ladder (policy alone) | 1320 / 1500 / 1700 / 1900 | duel vs start (searching) | wins / draws / losses |
|---|---|---|---|---|
| start | 1662 ± 13 | 87% / 68% / 42% / 27% | | |
| 1 | 1683 ± 13 | 88% / 68% / 44% / 33% | +34 ± 26 (54.9%) | 136 / 167 / 97 |
| 2 | 1699 ± 13 | 90% / 67% / 48% / 34% | +43 ± 28 (56.1%) | 155 / 139 / 106 |
| 3 | 1716 ± 13 | 88% / 71% / 51% / 35% | +47 ± 27 (56.8%) | 156 / 142 / 102 |
| 4 | **1713 ± 13** | 89% / 71% / 48% / 37% | **+60 ± 27 (58.5%)** | 160 / 148 / 92 |

On the 99k held-out human positions (the agreement is with the starting
network's 400-node search, the reanalyse targets):

| generation | human move match | agrees with start's search | value accuracy |
|---|---|---|---|
| start | 55.98% | 78.99% | 61.2% |
| 1 | 55.42% | 78.28% | 52.9% |
| 2 | 55.11% | 77.90% | 52.9% |
| 3 | 54.48% | 76.67% | 54.4% |
| 4 | 53.99% | 75.59% | 54.5% |

The games each generation played (the start played generation 1's):

| games | white wins | draws | black wins | half-moves | positions kept |
|---|---|---|---|---|---|
| 1 | 39.2% | 28.2% | 32.6% | 104.1 | 1,229,452 |
| 2 | 38.9% | 27.8% | 33.3% | 102.6 | 1,212,523 |
| 3 | 40.0% | 26.5% | 33.5% | 103.3 | 1,220,956 |
| 4 | 40.4% | 26.1% | 33.5% | 102.6 | 1,213,110 |

- **Self-play gains in both ways of playing.** Without search the policy rose
  51 points (± 18) over four generations, a straight-line fit gives +14 ± 4 a
  generation, about 3 points per hour of fatman. With search on both sides it
  beats the start by 60 ± 27, rising every generation. The reanalyse pilot,
  with the same search budget, reached 1690 and +6.
- **The difference is the value head.** Reanalyse trained it on human results
  as before; self-play trains it on the network's own games. It learned their
  draw rate in one generation (it gives a draw 31% on human positions, up from
  11%, against 26% draws in self-play and 12% in the human games), which costs
  value accuracy on human games (61.2% to 52.9%) but not strength: that
  settled after one generation and recovered a little.
- **It moves away from human play steadily,** about half a point of human move
  match a generation, and away from the start's own search faster. Neither is
  the goal; the ladder and the duel are.
- **No sign of a ceiling yet with search;** the ladder's gen 3 to 4 step (−3)
  is within its noise (± 18 between two ratings). Stalemates in self-play fell
  from 134 to 72 a generation and draws from 28% to 26%.

### Self-play learning-rate sweep: generation 1's games

`selfplay_lr_sweep.sh` on 2026-12-17, 06:14 to 10:12: the starting network
fine-tuned on generation 1's 12,000 games again, with the same seed, at higher
learning rates and with more passes. The held-out columns are on self-play
games from the same batch that no arm trained on.

| peak learning rate × passes | ladder (policy alone) | duel vs start (searching) | wins / draws / losses | held-out value loss | held-out search loss |
|---|---|---|---|---|---|
| 1e-4 × 1 (generation 1) | 1683 ± 13 | +34 ± 26 (54.9%) | 136 / 167 / 97 | 0.649 | 1.628 |
| 3e-4 × 1 | 1690 ± 13 | +50 ± 27 (57.1%) | 155 / 147 / 98 | 0.648 | 1.621 |
| 1e-3 × 1 | 1686 ± 13 | +53 ± 27 (57.6%) | 158 / 145 / 97 | 0.655 | 1.627 |
| 1e-3 × 3 | 1681 ± 13 | **−70 ± 27 (40.1%)** | 88 / 145 / 167 | **0.774** | 1.645 |

- **The policy alone doesn't care.** All four ladder ratings are within 9
  points of each other, well inside the noise.
- **One pass at 3e-4 or 1e-3 may help the search a little:** +50 and +53
  against +34. Each difference is within its ± 37, but both point the same
  way.
- **Three passes ruin the network for search,** 70 points *below* the start,
  while its policy is as good as the others'. The value head memorised the
  12,000 games' results: its loss on held-out games rose from 0.65 to 0.77.
  Every position of a game shares that game's one result, so 1.2M positions
  hold only 12,000 independent outcomes. The original AlphaGo hit the same
  problem and trained its value network on one position per game.
- So each batch of games supports about one pass. A higher learning rate is
  cheap to try, but more Elo per hour has to come mostly from more games.

### Self-play continued: generations 5–8 at 3e-4

`LR=3e-4 selfplay_run.sh` from generation 4, 2026-12-18 09:18 to 2026-12-19
04:22 (19 h): four more generations of 12,000 games each, everything as in
generations 1–4 except the fine-tune's peak learning rate (3e-4, the sweep's
best single pass, instead of 1e-4).

| generation | ladder (policy alone) | 1320 / 1500 / 1700 / 1900 | duel vs start (searching) | wins / draws / losses |
|---|---|---|---|---|
| 4 (1e-4) | 1713 ± 13 | 89% / 71% / 48% / 37% | +60 ± 27 (58.5%) | 160 / 148 / 92 |
| 5 | 1710 ± 13 | 89% / 72% / 50% / 34% | +69 ± 27 (59.8%) | 166 / 146 / 88 |
| 6 | 1717 ± 13 | 90% / 71% / 49% / 37% | +50 ± 27 (57.1%) | 154 / 149 / 97 |
| 7 | 1701 ± 13 | 87% / 70% / 49% / 34% | +37 ± 28 (55.3%) | 156 / 130 / 114 |
| 8 | 1715 ± 13 | 89% / 69% / 52% / 36% | +68 ± 27 (59.6%) | 164 / 149 / 87 |

| generation | human move match | agrees with start's search | value accuracy |
|---|---|---|---|
| 5 | 53.33% | 74.28% | 55.2% |
| 6 | 52.73% | 73.11% | 55.7% |
| 7 | 52.29% | 72.14% | 55.3% |
| 8 | 51.79% | 70.90% | 55.0% |

| games | white wins | draws | black wins | half-moves | positions kept |
|---|---|---|---|---|---|
| 5 | 41.3% | 25.6% | 33.1% | 102.5 | 1,211,754 |
| 6 | 40.9% | 25.3% | 33.8% | 103.0 | 1,218,471 |
| 7 | 41.0% | 26.2% | 32.8% | 103.0 | 1,219,117 |
| 8 | 41.3% | 25.9% | 32.7% | 104.6 | 1,237,988 |

- **Both measures levelled off.** The ladder has been flat since generation 3:
  a straight-line fit over generations 4–8 gives −0.5 points a generation,
  against +13.5 over generations 0–4. The duel with search averaged +56 over
  generations 5–8 (+46 over 1–4), with a fit over 4–8 of −1.6 a generation.
- **Generation 7's dip was noise.** Its duel fell to +37 after +69 and +50,
  and generation 8 came back to +68. Each duel is ± 27 on its own.
- **The higher learning rate didn't speed anything up,** but it probably isn't
  why the climb stopped: the ladder had already flattened at generation 3,
  before the change.
- **The duel only measures against the start.** A flat score against the
  start can hide later generations beating earlier ones, or self-play
  narrowing (getting better at beating itself, not others). A direct duel of
  generation 4 against generation 8 would separate these.
- Human move match keeps falling about half a point a generation and value
  accuracy on human games is flat at 55%; neither is the goal.

### Self-play transfer: the 20 × 256 on the 10 × 128's games

`selfplay_transfer.sh` on 2026-12-19, 04:22 to 11:18: the 20 × 256 final
fine-tuned, one pass at a peak learning rate of 3e-4, on games the 10 × 128's
self-play had already played. Once on generation 1's 12,000 games alone (the
10 × 128 learned from exactly those, with the same settings, in the sweep
above) and once on all eight generations' 96,000 games (9.3M positions).
Each fine-tune is rated on the ladder and in a duel against the 20 × 256 it
started from, both sides searching 400 nodes. The start's own rating was
redone at 1,000 games a level (it had 100 before).

| network, games trained on | ladder (policy alone) | gain | 1320 / 1500 / 1700 / 1900 | duel vs its start (searching) | wins / draws / losses |
|---|---|---|---|---|---|
| 10 × 128, start | 1662 ± 13 | | | | |
| 10 × 128, generation 1 | 1690 ± 13 | +28 | | +50 ± 27 (57.1%) | 155 / 147 / 98 |
| 10 × 128, its own 8 generations (generation 8) | 1715 ± 13 | +53 | 89% / 69% / 52% / 36% | +68 ± 27 (59.6%) | 164 / 149 / 87 |
| 20 × 256, start | 1741 ± 13 | | 91% / 74% / 54% / 37% | | |
| 20 × 256, generation 1 | 1774 ± 13 | +33 | 93% / 76% / 57% / 43% | +79 ± 27 (61.1%) | 168 / 153 / 79 |
| 20 × 256, all 8 generations | **1805 ± 13** | **+64** | 94% / 79% / 62% / 46% | +55 ± 28 (57.9%) | 162 / 139 / 99 |

- **Per game, the bigger network learns a little more, not five times more.**
  From the same 12,000 games it gained +33 on the ladder against +28, and +79
  with search against +50. Neither difference is outside the noise (± 26 and
  ± 38), though both point the same way. Its own self-play would take about
  five times as long per generation, so on this evidence it is not worth it yet.
- **Training it on the small network's games is cheap and works.** All eight
  generations' games took 43 minutes of training and gave +64 on the ladder:
  1805, the best policy-alone rating so far, and 90 above the 10 × 128's own
  generation 8, which had played those games (the 20 × 256 started 79 above
  the 10 × 128). This is the KataGo route: a
  small network generates the games, a bigger one learns from them.
- **More games helped the ladder but not the duel.** +64 against +33 on the
  ladder, but +55 against +79 with search, a difference within its ± 39. The
  duel only compares each arm with the start, and one pass at 3e-4 over 9.3M
  positions moves the network further than over 1.2M, so the value head may
  have drifted further from what the search needs. Unresolved.
- Human move match fell from 57.6% to 56.7% (generation 1) and 54.3% (all 8).
  Not the goal.
- The bot plays the all-generations network since 2026-12-19 09:18, linked as
  `runs/2026-11-20x256-sp400-all8`.

### Stockfish as teacher: 100M ChessBench positions

`chessbench_run.sh` on 2026-12-19, 11:18 to 23:08: the 10 × 128 final
fine-tuned on 100M of ChessBench's positions (a fifth of them, one pass),
policy only, at two peak learning rates, then the 20 × 256 final at 1e-3.
Each 10 × 128 fine-tune took 78 minutes at 21,400 positions a second, the
20 × 256's 7.5 hours at 3,690. "Agrees with Stockfish" is on ChessBench's 62,560
test positions.

| network | ladder (policy alone) | 1320 / 1500 / 1700 / 1900 | agrees with Stockfish | human move match |
|---|---|---|---|---|
| start | 1662 ± 13 | 87% / 68% / 42% / 27% | 46.4% | 56.0% |
| 3e-4 | **1512 ± 13** | 64% / 46% / 31% / 22% | 53.2% | 47.8% |
| 1e-3 | **1522 ± 13** | 64% / 48% / 32% / 23% | 53.2% | 47.4% |
| 20 × 256 start | 1741 ± 13 | 91% / 74% / 54% / 37% | 47.5% | 57.6% |
| 20 × 256, 1e-3 | **1579 ± 13** | 68% / 53% / 38% / 31% | 56.2% | 48.1% |

| network | wins | draws | losses | drawn by repetition or stalemate while a rook or more ahead |
|---|---|---|---|---|
| start | 51.2% | 9.9% | 39.0% | 4.5% |
| 3e-4 | 15.9% | 49.0% | 35.1% | 41.3% |
| 1e-3 | 17.6% | 47.8% | 34.7% | 39.3% |
| 20 × 256 start | 58.8% | 10.5% | 30.7% | 5.1% |
| 20 × 256, 1e-3 | 20.3% | 54.2% | 25.5% | 45.7% |

| agrees with Stockfish, by move | 1–10 | 11–20 | 21–30 | 31–40 | 41–60 | 61+ |
|---|---|---|---|---|---|---|
| start | 46.5% | 48.1% | 47.4% | 45.3% | 42.6% | 38.3% |
| 3e-4 | 56.5% | 53.1% | 51.8% | 51.3% | 52.7% | 49.8% |
| 20 × 256 start | 46.8% | 49.4% | 49.0% | 46.6% | 43.5% | 38.4% |
| 20 × 256, 1e-3 | 58.8% | 56.4% | 55.6% | 54.0% | 54.8% | 52.1% |

- **150 points worse on the ladder, but it loses less.** It loses 35% of its
  games against the start's 39%. What it gave up are wins: four in ten games
  end drawn from positions where it is a rook or more ahead, 1,484 by
  threefold repetition and 166 by stalemate at 3e-4.
- **Not a data bug.** The start already agreed with Stockfish on 46% of the
  converted positions (49% against Stockfish at depth 16 on our own held-out
  positions in the reanalyse probe), and training raised that to 53%, most in
  the endgame (+10 points from move 41 on), where human data is thinnest.
- **Why it can't finish.** ChessBench labels each position on its own, from a
  board with no game history. In a won position many moves keep the win, and
  Stockfish's choice among them needn't make progress: it is winning either
  way and sees the rest with search. Our network has no input saying a
  position has occurred before, so once it shuffles it returns to the same
  positions until the game is drawn. Human players push for mate, and the
  human-trained network copies that. DeepMind's paper describes a similar
  problem for its own networks in won positions and works around it with
  Stockfish at play time.
- The learning rate made no difference (1512 against 1522, ± 18).
- **The 20 × 256 does the same, more so.** It learned more from Stockfish
  (56.2% agreement against the 10 × 128's 53.2%) and its losses fell further,
  from 30.7% to 25.5%, but it drew 46% of its games from a rook or more ahead
  and fell 162 points to 1579.

### The ladder with `--avoid-draws`

`match.py --avoid-draws` on 2026-12-20, 11:07 to 14:42: the same six networks
on the same ladder (1,000 games a level, the same openings), but when the
network is two or more pawns' worth of material ahead it skips any move that
stalemates, repeats a position from earlier in the game, leaves too little
material to mate, or reaches the 50-move limit, and plays its best move that
doesn't. Level or behind, it plays as before. The Lichess bot doesn't use it.

| network | ladder before | with the rule | 1320 / 1500 / 1700 / 1900 | wins | draws | losses |
|---|---|---|---|---|---|---|
| 10 × 128 start | 1662 ± 13 | 1675 ± 13 | 88% / 69% / 44% / 30% | 55.0% | 4.8% | 40.2% |
| 10 × 128, Stockfish 3e-4 | 1512 ± 13 | 1529 ± 13 | 67% / 48% / 32% / 21% | 21.2% | 42.1% | 36.8% |
| 10 × 128, Stockfish 1e-3 | 1522 ± 13 | 1541 ± 13 | 69% / 49% / 33% / 23% | 23.3% | 40.4% | 36.4% |
| 20 × 256 start | 1741 ± 13 | 1754 ± 13 | 92% / 78% / 52% / 40% | 62.8% | 5.3% | 32.0% |
| 20 × 256, Stockfish 1e-3 | 1579 ± 13 | 1605 ± 13 | 72% / 55% / 40% / 33% | 26.5% | 47.3% | 26.3% |
| 20 × 256, self-play all 8 | 1805 ± 13 | **1829 ± 14** | 94% / 82% / 64% / 49% | 69.7% | 5.4% | 24.9% |

| repetition draws completed by Stockfish's move while the network was a rook or more ahead | games |
|---|---|
| 10 × 128 start | about 9 |
| 10 × 128, Stockfish 3e-4 / 1e-3 | 1,207 / 1,200 |
| 20 × 256 start | 11 |
| 20 × 256, Stockfish 1e-3 | 1,423 |
| 20 × 256, self-play all 8 | 8 |

- **Every network gains, 13 to 26 points** (each difference ± 18, all six the
  same way). The bot's network, self-play all 8, gains 24: its draws fall from
  9.8% to 5.4% and every one of them becomes a win (996 losses before, 995
  after). The 20 × 256 start turns some into losses (1,229 before, 1,280 after).
- **It doesn't rescue Stockfish as teacher.** The Stockfish-taught networks
  still draw four games in ten. The rule works: the network no longer repeats a
  position itself. But it still makes no progress, so Stockfish's move
  completes the repetition, in 1,200 to 1,400 games each, against about 10 for
  the human-trained and self-play networks. In one, the 10 × 128 had a queen
  and three rooks against a king and knight and moved a rook up and down the
  h-file while the knight went back and forth. What the Stockfish labels took
  away is the habit of heading for mate, not just of avoiding repetition.
- **Self-play beats it at its own game.** The Stockfish-taught 20 × 256 loses
  26.3% of its games, the self-play one 24.9%: the gain in defence that the
  Stockfish labels bought, self-play bought too, without giving up the wins.

### Actor-critic self-play, no search: 2M games

`rl_run.sh` from the 10 × 128 final, 2026-12-20 19:30 to 2026-12-21 12:10:
two runs side by side on fatman's GPU, 2M games each, 15.5 hours of training
(about 128,000 games an hour each while sharing; about 200,000 alone). A as
described above, with no anchor; B with `--kl-coef 0.1`. Each checkpoint got
the ladder, and later a 4,000-game duel against the start with both sides
playing their top move (2,000 held-out openings, each once with each colour;
`duels-4000.jsonl` in each run directory).

| games | A: ladder | A: duel vs start | B (`--kl-coef 0.1`): ladder | B: duel vs start |
|---|---|---|---|---|
| 0 | 1662 | | 1662 | |
| 250k | 1679 | +17 | 1678 | +21 |
| 500k | 1674 | +25 | 1695 | +27 |
| 750k | 1664 | +28 | 1695 | +40 |
| 1M | 1666 | +33 | 1702 | +28 |
| 1.25M | 1695 | +30 | 1682 | +34 |
| 1.5M | 1697 | +41 | 1679 | +29 |
| 1.75M | 1692 | +55 | 1687 | +33 |
| 2M | 1695 | +45 | **1705** | +36 |

Every ladder rating is ± 13 and every duel ± 9. At 2M games A scores
91% / 70% / 47% / 30% on the four levels and B 88% / 71% / 49% / 34% (the
start: 87% / 68% / 42% / 27%). A's 2M network against B's: +7 ± 9 (51.1%).

| training games | entropy | KL from start | value loss | draws | score vs start (sampled) |
|---|---|---|---|---|---|
| A, first 250k | 0.42 | 0.43 | 0.834 | 23% | 82% |
| A, last 250k | 0.23 | 0.67 | 0.809 | 24% | 89% |
| B, first 250k | 1.05 | 0.06 | 0.804 | 16% | 71% |
| B, last 250k | 1.04 | 0.08 | 0.781 | 16% | 77% |

- **About +30 on the ladder, then a plateau.** Averaged over the last four
  checkpoints A is at 1695 and B at 1688, against the start's 1662. Single
  ratings swing by ± 13, and B's lead at 1M (36 points) turned into A's lead
  at 1.5M (18): neither run is ahead, and their final networks are level
  head-to-head.
- **Quick to get there, but short of search self-play.** B reached 1695 after
  500,000 games, 3.8 hours with the GPU shared (about 2.5 alone). Search
  self-play's first generation reached 1690 in about the same time, but it
  went on to about 1711 (generations 4–8). Without search the policy learns
  only from the moves it happened to play and one result a game; search gives
  every position a better target.
- **Without the anchor, the policy narrows and learns its family's habits.**
  A's entropy fell from 1.27 (the start's) to 0.23, and repetition draws in
  its training games rose from 17% to 20%. Its duel against the start kept
  climbing, to +45 and +55, while its ladder stayed near +33: part of what it
  learned beats the start but not Stockfish. B's duel, about +33, matches its
  ladder. The sampled score against the start (89% for A) says little about
  top-move strength: it rises mostly because the start, sampling at
  temperature 1, blunders.
- **The anchor cost nothing on the ladder.** B stayed near the start (KL 0.08
  against A's 0.67) with the same spread of moves, and its value head improved
  more (loss 0.804 to 0.781). A narrower policy explores less and is a worse
  prior for search, so B is the better network to build on.
- The 512-game duels in `duels.jsonl` (± 24) were too coarse to follow this;
  the 4,000-game duels were played afterwards on the same checkpoints.
