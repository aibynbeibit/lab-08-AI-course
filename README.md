# ShopLearn

A deterministic, resumable tabular Q-learning command-line program for the supplied inventory shop. It also evaluates a saved policy and compares the three Lab 07 routes.

## Requirements

Use Python 3.12 and Git. From the repository root, create a virtual environment and install the pinned dependency:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Train and evaluate

Train for 1,000 shop days and save a checkpoint:

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 7 --out checkpoint.json
```

Evaluate that saved policy:

```bash
python -m shoplearn evaluate checkpoint.json
```

Continue for 500 more days in a later session, updating the same checkpoint:

```bash
python -m shoplearn train --fee 200 --days 500 --seed 7 --resume checkpoint.json --out checkpoint.json
```

A new output path also works with `--resume`. The checkpoint stores the Q table, visit counts, shop and learner random-number states, current inventory state, and training settings. This makes a resumed run continue from the next day without replaying past training. When resuming, `--fee` and `--seed` are required and must match; optional learning settings must match too.

Defaults are `--alpha 0.5`, `--half-life 50`, and `--epsilon 0.2`. Use `--half-life inf` for a constant step size. The discount factor is 0.95.

## Compare the three routes

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

This prints one JSON object with the optimum and the route summaries. The seed set is zero through `n-seeds - 1`; at least two seeds are required.

## Errors and checkpoint safety

Commands that cannot run print a short `error:` message to standard error, return a non-zero status, and do not write an output checkpoint. Checkpoints are validated before use and written atomically so an interrupted save does not leave a partial file.

`lab08_core.py` is the supplied shop and evaluation harness and is unchanged.
