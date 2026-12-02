# nonogram-solver-v1

A nonogram solver for the make.fun `nonogram-solver-01-run-20261202` bounty.

Approach: exact line solving (forward/backward dynamic program over block
placements), propagation to a fixed point through dirty rows and columns,
probing of cells in the most constrained lines, and depth-first search with
backtracking, branching on the first unknown cell of the line with the fewest
unknowns. Work is budgeted in line solves, never in wall-clock time, so two
runs on the same input are byte-identical. A puzzle that exhausts its budget
is still answered with its best partial grid (unknowns as empty).

## Run

```sh
node main.ts
```

Reads puzzles from `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and
writes `/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`).

## License

0BSD — see LICENSE.
