# CSI 5341 project

Post-training compression of the released VLA-JEPA LIBERO policy. The project is finished: the
report (`report/`) and the presentation film (`video/site/`) are final. Only fixes to those two
should land now; do not start new runs or add infrastructure.

## Layout

| Path | Holds |
|---|---|
| `report/` | `main.tex` and the PDF; `plots/` builds every figure and `data/numbers.json` from `studies/` |
| `studies/` | Evidence behind every number in the report, one folder per study (`studies/README.md`) |
| `evaluation/` | Rollouts, timing, CUDA-graph engine and compression recipes; `compression/solution.py` is the fixed evaluator |
| `rsi/` | Dream-RSI search code (agents, sandbox, replay, loop); see `rsi/README.md` |
| `video/` | Presentation film (`video/site/`) with its recorded narration audio and word timings |
| `docs/` | `COMMANDS.md`, one command per task |

## Checks

Run before every commit (CI runs the same):

```sh
uv run --no-sync ruff check . && uv run --no-sync ruff format --check . && uv run --no-sync pytest -q
```

`tests/test_docs.py` fails when a doc names a missing path or an unknown `vla-*` command. Fix the
doc, not the test.

## Report

Every number in the report comes from `report/plots/`, which reads `studies/`. After changing
evidence or plotting code, run `vla-report-plots`, check that `report/data/numbers.json` changed
only where intended, and rebuild the PDF with `cd report && latexmk -pdf main.tex`.

## Evidence rules

- Smoke (10 episodes), development (100) and reserved (500) are separate. Reserved results never
  guided selection; never pool phases.
- Offline action error is not LIBERO success.
- Never commit weights, datasets, checkpoints, credentials, virtualenvs or machine-specific paths.
- LeRobot stays pinned at `30074f7f1358b3c015ae1750017200e86e9c4eb6`.
