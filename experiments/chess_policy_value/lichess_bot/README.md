# lichess_bot

Plays the network on Lichess through a BOT account, with a dashboard to pick
the checkpoint and the way it plays, send and answer challenges, watch games
and keep score. Made for matches against other people's engines: both sides set
up a bot account and challenge each other.

```bash
python -m chess_policy_value.lichess_bot            # the bot, and its dashboard on http://127.0.0.1:8765/
python -m chess_policy_value.lichess_bot account    # which account the token belongs to, and its ratings
python -m chess_policy_value.lichess_bot upgrade    # turn that account into a BOT account (irreversible)
```

## Setting up an account

1. **Make a new Lichess account for the bot.** It must not have played a single
   game: the upgrade refuses accounts that have.
2. **Create a token** while signed in as that account:
   [lichess.org/account/oauth/token/create](https://lichess.org/account/oauth/token/create?scopes[]=bot:play&description=chess_policy_value+bot),
   with only "Play games with the bot API" (`bot:play`) ticked.
3. **Store it on the machine that will run the bot**, readable by you alone:

   ```bash
   mkdir -p ~/.config/chess_policy_value
   install -m 600 /dev/null ~/.config/chess_policy_value/lichess_token
   $EDITOR ~/.config/chess_policy_value/lichess_token      # paste the token, save
   ```

   `$LICHESS_BOT_TOKEN` overrides the file; `--token-file` points elsewhere.
   Keep it out of the repository, which is public.
4. **Check it** with `account`, then **upgrade** with `upgrade`. The upgrade
   can't be undone, so it asks you to type the account name first. From then on
   the account can only play through the Bot API.

## Running it

On the training machine, from the experiment's directory, detached so it
outlives the SSH session:

```bash
setsid nohup python -m chess_policy_value.lichess_bot > runs/lichess_bot.out 2>&1 < /dev/null &
```

Run one copy per token: Lichess keeps one event stream per account, and a
second copy would knock the first one's off. It offers every `model-*.pt` under
`runs/*/` (`--runs` for another directory, `--model` for single files) and keeps
its settings, record and log in `runs/lichess_bot/`. It thinks on the CPU by default, which leaves a training
run's GPU alone. Compute in the dashboard's settings switches it to the GPU, or
changes the CPU threads, from the next move on, games in progress included,
without a restart. Search gets more positions per move on the GPU.

The dashboard listens on 127.0.0.1 only, because it can start and resign games.
From another machine, tunnel to it:

```bash
ssh -N -L 8765:localhost:8765 <training machine>     # then open http://localhost:8765/
```

`--host` binds it elsewhere (a VPN address, say). It accepts requests addressed
by IP address or `localhost`; add a host name with `--allow-host <name>`.

## The dashboard

- **Header and tiles:** connection state, games played, the score (won, drawn,
  lost) and the account's Lichess ratings.
- **Games in progress:** the board, clocks, the move it just played with how long
  it thought, the value head's win / draw / loss view of the position, the
  leading candidate moves (policy probability, and with search, share of visits
  and value), and the expected score after each of its moves as a line.
  Abort and resign buttons.
- **Challenge someone:** a username, time control, colour and rated or casual.
  Outgoing challenges can be cancelled; incoming ones wait here for a click in
  manual mode.
- **Online bots:** every BOT account connected to Lichess right now, with its
  bullet, blitz, rapid and classical ratings, our record against it, and how it
  last answered us. Filter by name or by rating near ours at the chosen time
  control, sort by any column, tick up to 20 and challenge them all at once.
  Below it, matchmaking (see [Finding opponents](#finding-opponents)).
- **Settings:** which checkpoint, how it plays, and which challenges it takes.
  A game keeps the settings it started with, so changes apply from the next one
  and each finished game belongs to one configuration. Compute (CPU or GPU, and
  CPU threads) is the exception: it applies from the next move, and the record
  counts how many moves each device played.
- **Log:** the last lines of the log, and the command the bot was started with.
- **Record:** score by opponent, by checkpoint and mode, and by speed; the recent
  games with links to Lichess; the log.

## How it plays

| mode | what it does |
|---|---|
| search (default) | A PUCT tree search, as in AlphaZero: the policy head decides which moves to look at, the value head judges the positions reached, mate and draws are scored by the rules. Plays the move it visited most. Spends about 1/30 of the remaining clock plus most of the increment per move, capped by "max seconds"; under 2 s left, it plays the policy move. |
| policy | One forward pass; plays the policy head's most likely legal move. Instant. This is how `match.py` plays, so its Stockfish-ladder ratings (shown next to each checkpoint, from the run's `matches-ladder.jsonl` if it has one, else `matches.jsonl`) describe this mode. |

Search is much the stronger. On 2026-12-12, with `model-00400.0M.pt` on both
sides, search at one second a move (about 1,100 positions, on one CPU thread of
the training machine) played policy-only from 20 held-out openings, each with
both colours: 39 wins, 1 draw, no losses. A network playing itself exaggerates
the gap, so expect less against other engines, and the experiment's Stockfish
ratings say nothing about search. It runs about 550 positions a second on a
laptop CPU, batched 8 at a time.

Other settings:

- **Opening variety:** with a temperature above 0, the first N plies are sampled
  from the policy (or from the search's visit counts) instead of always taking
  the top move. Two deterministic engines otherwise replay the same game every
  time they meet with the same colours.
- **Draws:** it accepts a draw offer, or claims a threefold repetition or the
  fifty-move rule, when the value head gives it an expected score (win + draw / 2)
  below the threshold. 0 never takes a draw; 0.35 is the default.
- **Challenges:** which speeds, rated or casual, bots or humans, an optional list
  of usernames, and how many games at once. Anything else is declined with the
  matching Lichess reason. Variants other than standard (and standard from a set
  position) are always declined: the network only knows standard chess.

Games that never start are aborted, not a setting: if the opponent in a real-time
game hasn't made its first move after 2 minutes, the bot aborts the game, which
Lichess allows until both sides have moved. Lichess usually aborts these itself,
but in December 2026 it kept one open for 30 hours: an opponent accepted, never
moved as white, and the bot sat busy, so matchmaking stopped.

## Finding opponents

Lichess has no matchmaking for bots: they can't use the lobby, so a bot plays
only when it challenges someone or accepts a challenge. There are two ways to
find games besides waiting:

- **Challenge from the online list.** Each accepted challenge starts a game, so
  ticking several bots can start several at once. Once "games at once" games are
  under way, the challenges still open are withdrawn. Two bots accepting in the
  same instant can still make one game too many.
- **Matchmaking, off by default.** After the bot has been idle for the set number
  of minutes, it challenges a random online bot that has played that time control
  and is rated within the set range of our rating at that speed. (A new account's
  ratings are placeholders, 3000 ± 500 here, so until we've played that speed,
  "our rating" is the one at the speed we've played most, or 1500.) It sends one
  challenge at a time, and at most one every "between challenges" minutes (10 by
  default) whether it is accepted, declined, ignored or refused. A bot that
  declines is left alone for an hour, or 20 minutes if it said "later"; one that
  doesn't answer, for an hour. If Lichess rate-limits the challenges, matchmaking
  pauses for 10 minutes, or the gap if that's longer, and doubles the pause each
  time, up to 2 hours. The status line under its settings says what it is doing.
  A matchmade game takes a slot like any other, so a friend's challenge that
  arrives meanwhile is declined as "later" unless "games at once" leaves room.

  Lichess allows each account 200 challenges a day (`challenge.create.user` in
  its source): a challenge to a bot counts 1, to a person 5, and to someone who
  follows us nothing. Declined and refused challenges count too, and the day runs
  24 hours from the first challenge. Past that, every challenge gets HTTP 429 and
  just "Too many requests. Try again later." The gap used to be a fixed minute,
  which used up the day in three and a half hours on the first night. Ten minutes
  apart is at most 144 a day, which leaves room for the online list.

Lichess withdraws a real-time challenge nobody answers within 20 seconds. The bot
token can't list our own challenges, so the bot forgets an unanswered one after
25 seconds and sends a cancel in case it is still open. Bots answer within a
second or two, so this matters only when challenging people.

## The record

`runs/lichess_bot/games.jsonl` has one line per finished game: the Lichess id and
link, colour, opponent and rating, speed, how it ended, our score (1, ½, 0, or
null if aborted), the rating change, every move, the checkpoint and play
settings, the expected score after each of our moves, and the mean thinking
time and positions searched.

## Trying it without Lichess

`tests/fake_lichess.py` is enough of the Bot API to play against: one BOT
account, an opponent who plays random legal moves and challenges every twenty
seconds, and 40 made-up online bots that accept, decline or ignore challenges at
random.

```bash
python -m chess_policy_value.lichess_bot.tests.fake_lichess --port 9999 &
LICHESS_BOT_TOKEN=x python -m chess_policy_value.lichess_bot --lichess-url http://127.0.0.1:9999 \
    --state /tmp/bot-trial
```

## Files

| file | what |
|---|---|
| `lichess.py` | the Bot API calls and ND-JSON streams |
| `engine.py` | checkpoints, the policy and search players, time per move |
| `search.py` | the PUCT search |
| `bot.py` | challenges, games, settings, the record |
| `dashboard.py`, `dashboard.html` | the web page and its JSON API |
| `tests/` | unit tests, and whole games against the fake server |
