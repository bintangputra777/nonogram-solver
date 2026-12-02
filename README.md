[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=gr3weejb)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/bintangputra777/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=gr3weejb)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/bintangputra777/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=gr3weejb)

# Nonogram Solver

A deterministic nonogram solver in plain JavaScript (Node 22, no dependencies), built for make.fun's "Build the best nonogram solver" bounty. It reads each puzzle from `/input/<id>/puzzle.txt` and writes a clue-satisfying grid to `/output/<id>/solution.txt`, always answering every instance in valid format.

## Approach

- **Exact line solving.** Each row and column is solved with a small automaton DP (states are "block j, t of its cells placed"), stepped cell by cell with bitset transitions, forward and backward, so a cell is forced exactly when only one of its values survives in some placement of its line. Propagation iterates those deductions to a fixpoint, with per-line result caching.
- **Belief propagation for global evidence.** These puzzles are planted at random, so most lines start with far more slack than block length and line solving alone forces almost nothing. The solver therefore runs belief propagation over the same automaton: each line repeatedly computes its cells' fill probabilities under placement distributions weighted by the perpendicular lines' messages (damped, iterated to convergence on the clean propagated grid). The combined beliefs sharpen toward the planted grid and order the search.
- **Singleton consistency.** Unknown cells are probed both ways under a small work cap; a side that contradicts forces the other, and a cell both sides set the same way is forced. Rounds repeat until nothing new is forced.
- **Placement probing and branching.** The search branches on whole placements of the most constrained line, most likely first under the beliefs. Placements that already contradict under full propagation are eliminated before branching (lazily, as backtracking demands them); a line with one surviving placement is forced.
- **Restarts and budgeting.** Dives are capped by node count on a Luby restart schedule with seeded jitter in placement order, escaping subtrees poisoned by an early wrong placement. All effort is budgeted in counted work units, never by the clock, and every random choice comes from a seeded PRNG, so two runs produce byte-identical output. Easy puzzles are banked first; leftover budget is poured into the unsolved ones in growing slices.

## Practice results

On the kit practice set (10 puzzles), verified with an independent clue checker:

| Puzzle | Size | Result | Time |
|---|---|---|---|
| i001 | 22×17 | solved | 0.02 s |
| i002 | 23×20 | solved | 0.01 s |
| i003 | 30×24 | solved | 0.06 s |
| i004 | 26×21 | solved | 0.01 s |
| i005 | 44×43 | solved | 0.8 s |
| i006 | 49×40 | solved | 0.2 s |
| i007 | 61×66 | unsolved | budget |
| i008 | 60×67 | unsolved | budget |
| i009 | 65×69 | unsolved | budget |
| i010 | 65×68 | unsolved | budget |

**Practice score: 600,000 (6/10 solved)** in about 9 s total, versus the house baseline `line-guess 1.0.0` at **200,000 (2/10)**. Two consecutive runs on the practice inputs produced byte-identical outputs. The 60–70 tier puzzles are near the phase transition for random nonograms (line slack ≈ 14 against average block length ≈ 2) and remain out of reach within the shared 60 s budget; they still receive well-formed grids.
