# rsi

This is our implementation of Dream-RSI ([arXiv:2609.14858](https://arxiv.org/abs/2609.14858)),
used for the compression searches in the report.

A search is a tree of attempts. For each node, a discovery agent gets a copy of its parent's
workspace (the root is `workspace_template/`), edits `solution.py` and writes `proposal.md`.
Our fixed evaluator (`evaluation/compression/solution.py`) then loads the released policy, runs the
agent's `compress()` and scores the result. Agents run inside a `bwrap` sandbox (`sandbox/`), and
no agent ever sees a reserved-episode result. Each node's change is saved as a patch
under `studies/<study>/cycles/`.

After each cycle, a second agent (`policy_dev/`) rewrites the rule that decides which node to
expand next, and we keep the new rule only if it does better when replayed on recorded trees.
`loop/` runs cycles one after another and can run detached; `agents/` wraps the two CLI backends
we used (`pi` and `claude`).

Commands are in [docs/COMMANDS.md](../docs/COMMANDS.md) under `vla-rsi`.
