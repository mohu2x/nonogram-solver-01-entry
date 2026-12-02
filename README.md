# Nonogram solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Run `node main.ts` with Node 22.18 or later. The solver reads ten puzzles under `/input` and writes `solution.txt` under each corresponding directory in `/output`. Set `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` to use local paths.

The search uses complete line propagation and two-color probing. For larger puzzles, belief propagation guides the guesses, and constraints learned from contradictions guide backtracking and restarts. The solver divides a fixed work budget among the ten puzzles and verifies every completed grid against its clues before writing it.
