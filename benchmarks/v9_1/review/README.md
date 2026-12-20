# Follow-up experiments

Run `python benchmarks/v9_1/review/summarize.py` to read the two archived
JSONL files with the Python standard library.

## Three objectives

We compared the mixed default with four changes to decomposition, the
existing compact preset and pymoo 0.6.2 MOEA/D (21 directions, 5 neighbors).
The four changes keep 24 subproblems, 6 neighbors, the same variation,
replacement cap and exploration coefficient.

- Lattice uses 21 Das–Dennis directions plus three maximin additions.
  Generating weights consumes a different random stream, so the initial
  samples can change even at the same seed.
- LCB uses normalized PBI for replacement and a unit weight vector for
  screening with penalty 5. Both projections use the lower confidence bound.
- Mean uses the GP posterior mean for perpendicular distance only.
- Combined adds the lattice to Mean.

Median IGD+ at 8 variables and 200 calls, seeds 131–230 (lower is better).

| Problem | Mixed | Lattice | LCB | Mean | Combined | Compact | pymoo |
|---|---:|---:|---:|---:|---:|---:|---:|
| DTLZ1 | 42.677 | 43.324 | 34.495 | 34.623 | 35.136 | 16.976 | 23.935 |
| DTLZ2 | .08964 | .08347 | .15370 | .13047 | .10853 | .22210 | .22329 |
| DTLZ3 | 111.05 | 115.12 | 105.35 | 109.38 | 107.35 | 45.063 | 73.495 |

For seeds 1001–1040 we reused the [study design](../generalization/README.md)
and restricted this comparison to three objectives. Targets are DTLZ1/3 at
8, 12, 20 and 30 variables and 100/200/500/1000 calls. Controls are DTLZ2/4
and WFG4/9. Sensitivity covers LINK1/3 and 5 or 20 cosine periods on DTLZ1/3.
Both latter groups use 12 variables and 100/200/500 calls.

| Variant | Lower median vs mixed, targets /32 | Controls /12 | Sensitivity /18 | Significant wins / losses |
|---|---:|---:|---:|---:|
| Lattice | 7 | 6 | 3 | 0 / 0 |
| LCB | 16 | 0 | 12 | 4 / 12 |
| Mean | 15 | 2 | 10 | 4 / 9 |
| Combined | 12 | 4 | 8 | 1 / 6 |
| Compact | 30 | 0 | 18 | 40 / 12 |

The last column uses two-sided exact paired sign tests excluding ties,
Holm-adjusted across 5 × 62 comparisons at 5%. Checkpoints share trajectories.
The two cohorts total 7,140 trajectories and 19,460 observations. These seeds
were used in previous studies. Treat this as a comparison on known cases.
None of the structural variants supports changing the default. Compact remains
an explicit trade-off, especially poor on the controls.

To reproduce in a separate environment with the [study versions](../generalization/README.md),
apply the research patch to its original revision only. The experimental
selector exists only in this worktree.

```sh
git worktree add --detach ../ga-study 12b14fdd37d7abe8c70a4416e9a377676b0f68a9
git -C ../ga-study apply "$PWD/benchmarks/v9_1/review/ablation.patch"
python -m pip install ../ga-study
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WORKERS=6 python ../ga-study/benchmarks/v9_1/generalization/evaluate.py fresh.jsonl.gz
```

## Routing

Seeds 51–62, rotating solver order within each pair or triple, six concurrent
groups. The deadline includes construction. We recomputed costs and recorded
input hashes. These timed comparisons shared CPU with other work. Small
differences may reflect scheduling. The reference is the best known CVRP
cost or TSPLIB optimum, not a concurrent reference solver.

Median CVRP gap (%) at 2 and 5 seconds. Prior means unpruned route-pair SWAP*
at 12b14fd. Pruned won 67/96 pairs against default and 53/96 against prior.

| Instance | Default 2s / 5s | Prior | Pruned |
|---|---:|---:|---:|
| X-n195-k51 | .738 / .500 | .683 / .509 | .679 / .493 |
| X-n336-k84 | 2.806 / 2.177 | 2.731 / 2.052 | 2.738 / 1.992 |
| X-n819-k171 | 3.422 / 3.016 | 3.302 / 2.817 | 3.121 / 2.717 |
| X-n1001-k43 | 5.117 / 4.867 | 4.988 / 4.231 | 4.833 / 4.383 |

Pruning tracks the start of the previous pair scan. A later move can make
an earlier pair worth revisiting. Phase changes and counter wrap invalidate
the cutoff. Pair iteration still charges work. In a separate local-search
check on these instances (seeds 1–200, initialization ordinal equal to seed,
one warm-up improvement for even seeds, work limit 10^9), all 1,600 final
costs agreed. Total work fell 15.08% with 20 neighbors and 13.48% with five.
These are work units, not elapsed time.

Mean TSP gap (%) for the isolated double-bridge change.

| Instance | Default 2s / 5s | Geometric 2s / 5s |
|---|---:|---:|
| rat783 | .465 / .384 | .536 / .376 |
| pcb1173 | .832 / .502 | .818 / .643 |
| fl1577 | .933 / .610 | .983 / 1.002 |
| pr2392 | 1.572 / 1.141 | 1.491 / 1.231 |

With `TspConfig.geometric_kick` enabled, half the eligible kicks attempt
four separated cuts by walking nearby cities (at least 24 cities and four
neighbors). After 24 unsuccessful trials the original cuts are available.
Only 39/96 paired wins and three lower means in eight cells support keeping
this experimental option off. The CodinGame export excludes it.

To rerun, set LIBGA_DATA_DIR to a directory containing cvrplib/NAME.vrp
and tsplib/NAME.tsp.gz (TSPLIB EUC_2D files from mastqe/tsplib at
775541365dc3f7f3cd6faa8d0e206036d2c45e0e). Use separate install targets
with the benchmark dependencies available.

```sh
git worktree add --detach ../ga-prior 12b14fdd37d7abe8c70a4416e9a377676b0f68a9
python -m pip install --no-deps --target ../prior-wheel ../ga-prior
python -m pip install --no-deps --target ../current-wheel .
PREVIOUS_WHEEL="$PWD/../prior-wheel" PYTHONPATH="$PWD/../current-wheel" OPENBLAS_NUM_THREADS=1 python benchmarks/v9_1/review/routing.py fresh.jsonl
```
