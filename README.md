# ml-experiments

Unrelated machine-learning experiments, one per directory under `experiments/`.
Each is self-contained, with its own README, tests and dependencies, and none
imports another. They share a virtualenv and nothing else.

| experiment                                                    | started | question                                                                                               |
|---------------------------------------------------------------|---------|--------------------------------------------------------------------------------------------------------|
| [`game_agent_bench`](experiments/game_agent_bench/)           | 2026-08 | Train agents for four games with a GA and a DQN; can you tell honestly whether one beats another?      |
| [`detector_distillation`](experiments/detector_distillation/) | 2026-12 | Can a small object detector learn from a large one's output instead of human labels, and at what cost? |
| [`chess_policy_value`](experiments/chess_policy_value/)       | 2026-12 | Can a small network play chess by imitating strong humans, with no search, and where does it break?    |

## Setup

```bash
source setup.bash
```

That is the whole thing. It creates `.venv` if missing, installs the
requirements when any of them has changed, and activates the environment.
Source it again any time — the common case does no work and returns in a few
milliseconds.

It must be **sourced, not executed**, since it changes your current shell. It
refuses to run any other way, and it deliberately avoids `set -e` and `exit` so
that a failure never closes your terminal.

Once active, `python` is the venv's, and `PYTHONPATH` includes `experiments/`,
so every experiment's modules run as `python -m <experiment>.<module>` from any
directory. Leave with `deactivate`.

## Running tests

From the repo root:

```bash
python -m unittest discover -s experiments/<experiment> -t experiments   # one experiment
python -m unittest discover -s experiments -t experiments                # all of them
```

## Conventions

- **One directory per experiment.** Everything it produces stays inside it:
  code, tests, notebooks, models, and large or regenerable output in its own
  `data/` and `runs/`, which are gitignored.
- **No imports across experiments.** To reuse something from an old one, copy
  it. Old experiments stay as they were, and new ones don't inherit their
  assumptions.
- **No shared library** until two active experiments need the same code, and
  only for code that belongs to neither.
- **Descriptive snake_case names.** Each directory is a Python package, so the
  name must be a valid identifier and can't start with a digit; the start date
  goes in the table above instead.
- **Dependencies live with the experiment**, in
  `experiments/<experiment>/requirements.txt`. The root `requirements.txt` only
  includes them.

To start one: create `experiments/<name>/` with an `__init__.py`, a `README.md`,
a `requirements.txt` and a `tests/` package, include its requirements from the
root `requirements.txt`, and add a row to the table above.
