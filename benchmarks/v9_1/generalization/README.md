# Where compact SBX helps

**Keep mixed DE/SBX as the default.** Try [compact SBX](../README.md) with
a small evaluation budget on rugged multi-objective problems. In this study
the preset often approached the DTLZ1 and DTLZ3 fronts faster. It also
lost ground to pymoo MOEA/D at larger budgets in low dimensions. On six
other standard problems the libga default had lower median IGD+ in 19 of
20 settings. Test both modes on representative inputs before switching.

## Dimensions and budgets

The preset and solver defaults were frozen at [e3a2f28](https://github.com/yoch/libga/commit/e3a2f28286c93d74fcc079e84e63278a0c800e4b).
The comparison used 40 new seeds (1001–1040). Each cell shows the percentage
reduction in median IGD+ against pymoo MOEA/D with 21 directions, followed by
the number of paired wins out of 40. Negative values favor pymoo. A dagger
marks a two-sided sign test with Holm-adjusted p < 0.05.

| Problem | Variables | 100 calls | 200 calls | 500 calls | 1,000 calls |
|---|---:|---:|---:|---:|---:|
| DTLZ1 | 8 | +55.2% (34) † | +28.3% (22) | -43.7% (10) † | -91.8% (6) † |
| DTLZ1 | 12 | +54.4% (37) † | +48.2% (38) † | -0.4% (20) | -39.8% (11) † |
| DTLZ1 | 20 | +38.7% (38) † | +58.4% (40) † | +37.8% (34) † | +1.7% (21) |
| DTLZ1 | 30 | +28.8% (36) † | +50.3% (40) † | +57.1% (39) † | +33.8% (35) † |
| DTLZ3 | 8 | +63.8% (37) † | +35.9% (35) † | -26.8% (16) | -74.7% (7) † |
| DTLZ3 | 12 | +59.9% (37) † | +56.7% (38) † | +16.6% (30) † | -18.8% (13) |
| DTLZ3 | 20 | +34.0% (33) † | +65.5% (38) † | +54.0% (38) † | +21.9% (28) |
| DTLZ3 | 30 | +32.2% (38) † | +58.0% (37) † | +66.8% (39) † | +44.1% (37) † |

Compact SBX had a lower median in 25 of 32 settings. Paired tests favored
compact SBX in 22 and pymoo in four, leaving six inconclusive. For example,
the original 8-variable DTLZ1 result at 200 calls retained a positive median
gain but only 22 wins on these seeds. At 1,000 calls its median IGD+ was
16.36 versus 8.53. All methods had zero median hypervolume across this grid.
The distance gains do not establish convergence, coverage or a speedup.

### Removing both the original dimension and budget

The table below combines 12, 20 and 30 variables with 100, 500 and 1,000
calls. It reports geometric gains and 95% bootstrap intervals across seeds.
Matching the population size and neighbor count reduces the advantage.
The rest of the operators differ, so this comparison cannot isolate a single
cause.

| Reference | DTLZ1 | DTLZ3 |
|---|---:|---:|
| pymoo MOEA/D, 21 directions | 28.5% [23.9, 32.8] | 39.2% [35.2, 43.2] |
| pymoo MOEA/D, 6 directions | 14.6% [8.1, 20.3] | 26.0% [21.3, 30.7] |
| libga mixed default | 49.0% [46.0, 51.8] | 50.9% [48.5, 53.3] |

## Transfer and sensitivity

DTLZ1 and DTLZ3 share the same multimodal distance term. In LINK1 and LINK3,
a piecewise linear transformation moves each tail optimum to 0.25 + 0.5 times
the first variable while preserving the attainable front. The frequency
controls change the ten cosine cycles in the distance term to five or twenty.
At 200 calls all six variants still favored compact SBX. They share structure
with the development problems, so specialization remains a concern.

The table uses the same gain and win conventions as above. ZDT uses 20
directions and two objectives. Other cases use 21 directions and three
objectives. WFG uses four position variables. These tests are exploratory.

| Problem | Variables | 100 calls | 200 calls | 500 calls | 1,000 calls |
|---|---:|---:|---:|---:|---:|
| DTLZ2 | 12 | +8.6% (23) | +6.6% (23) | -35.9% (13) | — |
| DTLZ4 | 12 | -25.1% (4) | -31.3% (2) | -26.7% (3) | — |
| WFG4 | 12 | -37.7% (6) | -80.3% (3) | -173.4% (1) | — |
| WFG9 | 12 | -13.2% (8) | -17.5% (9) | -28.4% (9) | — |
| LINK1 | 12 | +48.0% (37) | +56.0% (34) | +19.5% (25) | — |
| LINK3 | 12 | +60.1% (37) | +63.9% (38) | +24.7% (32) | — |
| DTLZ1 / cycles 5 | 12 | +67.2% (34) | +61.9% (34) | +10.7% (24) | — |
| DTLZ1 / cycles 20 | 12 | +41.4% (30) | +35.5% (32) | -4.2% (23) | — |
| DTLZ3 / cycles 5 | 12 | +69.4% (37) | +58.1% (38) | +24.8% (29) | — |
| DTLZ3 / cycles 20 | 12 | +53.1% (39) | +55.5% (39) | +28.0% (25) | — |
| ZDT4 | 10 | +19.3% (28) | -14.1% (15) | -120.8% (2) | -271.5% (0) |
| ZDT6 | 10 | -1.3% (18) | -5.0% (13) | -9.7% (15) | +92.8% (34) |

## Reproduce the study

The [compressed JSONL](runs.jsonl.gz) combines the original three batches.
Its first record identifies the build. The other 15,520 records cover
4,400 trajectories and 3,360,000 objective calls. Budgets are checkpoints
on the same trajectory, including partial generations. Each score uses the
nondominated set of all evaluated objective vectors after deduplication.
The field `igd` contains IGD+ throughout. The three-objective reference
front uses 496 Das-Dennis directions. ZDT uses pymoo's sampled front.

From a fresh output directory, set `study` to this directory. To analyze
the archive, only NumPy and SciPy are required. To repeat the search,
install pymoo and build the wheel from the same checkout as evaluate.py. The study used Python 3.12,
NumPy 2.3.5, SciPy 1.17.0 and pymoo 0.6.2.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$study/summarize.py" "$study/runs.jsonl.gz"
python "$study/evaluate.py" fresh.jsonl.gz
mkdir fresh
(cd fresh && python "$study/summarize.py" ../fresh.jsonl.gz)
```

Use an absolute path for `study`. The evaluation script requires a new
output file. Parallel job order may differ. Compare the generated CSVs.

- `medians.csv` reports solver scores. The pymoo labels p6, p20, p21 and
  p91 use 6, 20, 21 and 91 directions with 4, 5, 5 and 10 neighbors.
  The libga labels mixed, sbx and compact denote the default, two-parent
  SBX alone and the full preset.
- `paired.csv` gives gains as 100 × (1 − compact median / reference median),
  intervals for differences of medians, and two-sided exact sign tests
  excluding ties. Holm correction covers the 32 primary settings separately
  for each reference.
- `aggregate.csv` uses the mean log IGD+ ratio over the nine settings per
  seed, then averages across seeds and converts back to a percentage gain.
  Holm correction covers the ten aggregate tests. Both analyses use 10,000
  paired bootstrap samples of whole seeds for 95% percentile intervals.
  These intervals quantify seed variation on the chosen problems.
