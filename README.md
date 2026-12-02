[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/UntaDotMy/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/UntaDotMy/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

A nonogram solver written from scratch in TypeScript, standard library only, no dependencies. It reads every puzzle from the input directory, solves each one, and writes a solution grid per puzzle.

How it works: each row and column is solved exactly with a dynamic program over its block placements, which finds every cell forced filled or forced empty. Rows and columns are propagated to a fixed point through a dirty-line queue, so only lines whose cells changed are re-solved. When propagation alone cannot finish a puzzle, a deterministic backtracking search takes over: it branches on the cell of the most constrained line whose single-line marginal is most extreme, tries the likelier value first, and can branch on a whole line when that line has only a few placements left. Placement counts come from the same counting dynamic program, so the branching follows exact marginals. The search is fully deterministic (fixed order, no clocks, no randomness), so two runs write identical bytes, and it never crashes or exits non-zero: a puzzle that resists solving still gets a valid-format grid.

Run it with `node main.ts`, giving the puzzle set with `MAKEFUN_INPUT_DIR` and the output directory with `MAKEFUN_OUTPUT_DIR` (defaults `/input` and `/output`). Each puzzle is a `puzzle.txt` with `<width> <height>`, then the row clues, then the column clues, and each answer is a `solution.txt` of `#` and `.` rows.
