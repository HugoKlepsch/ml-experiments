# ml-experiments

A collection of unrelated ML experiments. Each lives in its own directory under
`experiments/` and is self-contained; they share a virtualenv and nothing else.
No experiment defines what this repo is about.

## Working here

- Work inside the one experiment the task is about. Don't read other
  experiments for conventions, framing or vocabulary unless asked: each made its
  own choices for its own question, and they don't carry over.
- Something new gets a new directory, `experiments/<name>/`, with its own
  `__init__.py`, `README.md`, `requirements.txt` and `tests/`. Don't grow an
  existing experiment to host an unrelated idea.
- Never import across experiments. If an old one has something useful, copy it
  in and let the copies diverge.
- There is no shared library. Propose one only when two active experiments need
  the same experiment-agnostic code, and ask before creating it.
- Everything an experiment produces stays inside its directory: models,
  notebooks, web pages, and large or regenerable output in its `data/` and
  `runs/`, which are gitignored. Experiment-specific ignores go in the
  experiment's own `.gitignore`.
- Keep the root `README.md` neutral: it describes the repo and lists the
  experiments in its table, one line each. A new experiment adds its row there.
- One person works in this repo, so commit straight to `main`: no feature
  branches or pull requests unless asked.

## Names

Each experiment directory is a Python package named after it, so the name must
be a valid identifier: snake_case, descriptive enough to say what the
experiment is about without opening it (`detector_distillation`, not `detect`).
A module name can't start with a digit, so dates go in the README table, not
the name.

## Environment

`source setup.bash` creates or updates `.venv` and puts `experiments/` on
`PYTHONPATH`, so `python -m <name>.<module>` works from any directory. The root
`requirements.txt` only includes each `experiments/<name>/requirements.txt`; add
dependencies to the experiment's own file.

Tests for one experiment: `python -m unittest discover -s experiments/<name> -t experiments`.

## Machines

The laptop this is usually edited on has no CUDA GPU. A desktop with an
RTX 2080 is reachable over SSH, and it is the default place for anything that
trains a model, needs a GPU, downloads a dataset, or takes more than a few
minutes. Plan work around it rather than settling for what runs on the laptop.
Hostnames, access and the remote workflow are in `CLAUDE.local.md`, which is
gitignored because this repo is public; if it is missing, ask.
