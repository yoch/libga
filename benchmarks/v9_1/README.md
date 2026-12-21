# Opt-in search variants

## Surrogate MOEA/D

Use `cfg = libga.SurrogateMoeadConfig.compact_sbx()` in Python or
`auto cfg = ga::surrogate::SurrogateMoeadConfig::compact_sbx();` in C++.
Pass the returned config to SurrogateMoeaD. It is editable like the default config.

The preset favors rapid convergence on rugged problems with very few evaluations.
It uses six subproblems, four neighbors, up to four replacements and predicted
means for screening (kappa zero). Each SBX trial samples two distinct parent
indices, crosses each coordinate with probability 0.5 and adds a Gaussian step
to one random coordinate before clipping. The standard deviation is 0.025 of
the coordinate range. No problem name or known optimum enters the solver.

- The default keeps mixed DE/SBX and polynomial mutation after SBX.
- Setting `variation` to `sbx` skips DE and uses two sampled parents with polynomial
  mutation probability `max(mut_prob, 1/n)` and no forced coordinate.
- `sbx_single_mutation` replaces the SBX polynomial mutation with one Gaussian
  step using `mut_sigma`. The SBX branch then ignores `mut_prob`. This mode skips DE.

In Python use `cfg.variation = libga.MoeadVariation.sbx`. In C++ use
`cfg.variation = ga::surrogate::MoeadVariation::sbx;`. The former PR flags
`sbx_only` and `sbx_single_mutation` have been replaced by one choice.
Use `mixed` for neither, `sbx` for the first alone and `sbx_single_mutation`
for both. The second flag alone previously produced a hybrid. Choose either
mixed variation or single-coordinate SBX explicitly.

See the [follow-up benchmarks](review/README.md) for the decomposition
experiments, CVRP pruning and the archived TSP experiment.

### Choosing a profile

Start with mixed DE/SBX. Try compact SBX when evaluations are scarce and your
problem has many local optima. Compare the two on representative instances
and check front coverage as well as distance. Avoid choosing by dimension or
budget alone. Compact SBX beat the pymoo reference in 25 of 32 DTLZ1/3 settings
by median IGD+, yet fell behind on both problems at eight variables and
1,000 evaluations. The libga default beat compact SBX in 19 of 20 settings on
six other problems. See the [dimension, budget and transfer study](generalization/README.md)
for the complete grid, uncertainty estimates and reproduction instructions.

### Independent seed validation

[Raw JSONL, gzip](validation.jsonl.gz) contains the build and runner digests,
versions and 4,800 runs. Each solver received **200 objective evaluations** on
each of 100 seeds (131 through 230). All eight problems have eight variables.
Seeds 1 through 130 were used during development. The problems themselves
were known during development. [Earlier SBX experiment](mo.jsonl) used seeds
11 through 30 and the previous build.

Median IGD+ is lower for better approximation of the reference front. SA denotes
surrogate-assisted libga MOEA/D. W/T/L compares compact SBX to pymoo MOEA/D by
seed on unrounded scores. Both external solvers use pymoo 0.6.2.

| Problem | SA default | SA SBX | SA compact | libga MOEA/D | pymoo NSGA-II | pymoo MOEA/D | W/T/L |
|---|---:|---:|---:|---:|---:|---:|---:|
| DTLZ1-8D-3obj | 42.6765 | 29.4711 | 16.9757 | 46.9215 | 56.6374 | 23.9348 | 67/0/33 |
| DTLZ2-8D-3obj | 0.0896419 | 0.0974532 | 0.222104 | 0.221344 | 0.19584 | 0.223288 | 52/0/48 |
| DTLZ3-8D-3obj | 111.051 | 80.5506 | 45.063 | 135.003 | 135.313 | 73.4952 | 78/0/22 |
| WFG4-8D | 0.13434 | 0.189641 | 0.522536 | 0.397706 | 0.31763 | 0.414917 | 30/0/70 |
| WFG9-8D | 0.23439 | 0.213417 | 0.444477 | 0.384295 | 0.29626 | 0.396706 | 44/0/56 |
| ZDT1-8D | 0.402777 | 0.497649 | 1.1629 | 0.809256 | 0.761025 | 0.93064 | 33/0/67 |
| ZDT2-8D | 0.335017 | 0.335017 | 2.44725 | 1.40504 | 1.34734 | 1.53946 | 9/0/91 |
| ZDT3-8D | 0.501566 | 0.693959 | 1.43548 | 0.777036 | 0.668484 | 0.88686 | 24/0/76 |

The relative median reduction versus pymoo MOEA/D was **29.1% on DTLZ1** and
**38.7% on DTLZ3**. The 95% paired bootstrap intervals for compact minus pymoo
median IGD+ were [−9.48, −3.19] and [−36.20, −22.13]. Each interval uses
20,000 paired resamples of the 100 seeds with NumPy default_rng(16) and
percentile endpoints. Two-sided exact sign tests give p = 0.000874 and
p = 1.59e−8 on these two target problems.

All solvers scored zero hypervolume on DTLZ1 and DTLZ3 at the specified
reference points. The IGD+ gains measure closer approximation under a tight
budget. They do not establish convergence or a wall-time advantage.
**Keep the mixed default for general use.** The compact preset loses to it
on all six other problems, especially ZDT2. The default, plain SBX and
ordinary MOEA/D reproduced IGD+, hypervolume and front size exactly for all
2,400 shared keys against PR revision `04cd96f`.

The [realistic runner](../realistic/run.py) counts all objective calls including
partial generations and scores the nondominated set of all evaluated points.
To repeat, install the candidate wheel and use a fresh output file.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/v9_1/compare_mo.py candidate.jsonl
```

The archived run combined four 25-seed batches starting at 131, 156, 181 and 206.
Use `--start` and `--seeds` to run subsets. With a main wheel, `--baseline`
runs only the two original libga solvers.

### What changed the scores?

A follow-up control on the same validation seeds kept the compact population,
screening and replacement settings, with `variation = MoeadVariation::sbx` and
`mut_prob = 0` (polynomial mutation at 1/n). Its medians were 19.819 and
50.647. The compact settings account for much of the improvement over plain
SBX. Switching to the single Gaussian step further reduced both medians.

## CVRP route-pair SWAP*

Route-pair search is **off by default**. Try it when the granular candidate
lists miss profitable exchanges across overlapping routes. It can consider
customers outside each other's nearest-neighbor lists. The sector filter
skips disjoint sectors and the search can inspect many route pairs, so it
can miss useful exchanges or leave less time for other moves. Keep the
granular default until a paired test at your actual time limit shows a gain.

Set `cfg.route_pair_swap_star = True` on a Python `libga.CvrpConfig()` and pass
`config=cfg` to `CvrpSolver`. In C++, set `cfg.route_pair_swap_star = true`
on a `problems::CvrpConfig` passed to `problems::Cvrp`. The existing
`swap_star` switch must also be enabled. Both settings are available in C++
and Python. Default granular SWAP* stays unchanged. Pair mode uses in-place
swaps during granular search and searches overlapping angular sectors once
granular moves stop improving the solution. It caches the three cheapest
insertion edges per customer in both directions until the route pair changes.

[Raw paired runs](cvrp.jsonl) report median percentage gap to best known
cost below. Both modes use the same build. The timer includes solver construction.
Each instance ran on one worker with the four instances in parallel, under
shared machine load. Seeds 31–40 alternate which mode goes first. The runner
checks instance hashes, route coverage, capacity and rounded distances.
Pair mode won **61 of 80** paired runs. W/T/L compares it with the granular
default. These short timings cover only four instances and are exploratory.
Earlier trials showed losses at two seconds on several instances.

| CVRPLIB | Seconds | Default gap % | Pair gap % | W/T/L |
|---|---:|---:|---:|---:|
| X-n1001-k43 | 2 | 5.113 | 4.336 | 9/0/1 |
| X-n1001-k43 | 5 | 4.140 | 3.875 | 8/0/2 |
| X-n195-k51 | 2 | 0.580 | 0.504 | 8/0/2 |
| X-n195-k51 | 5 | 0.501 | 0.393 | 7/0/3 |
| X-n336-k84 | 2 | 2.530 | 2.381 | 6/0/4 |
| X-n336-k84 | 5 | 1.741 | 1.683 | 7/0/3 |
| X-n819-k171 | 2 | 3.132 | 2.962 | 9/0/1 |
| X-n819-k171 | 5 | 2.397 | 2.281 | 7/0/3 |

At a fixed budget of 250,000 work units the default reproduced all 40 decoded
route lists and costs of revision `04cd96f` on these instances and seeds.

```sh
for instance in X-n195-k51 X-n336-k84 X-n819-k171 X-n1001-k43; do
    OPENBLAS_NUM_THREADS=1 python benchmarks/v9_1/compare_cvrp.py "$LIBGA_DATA_DIR" "$instance" > "$instance.jsonl" &
done
wait
cat X-n*.jsonl > pairs.jsonl
python benchmarks/v9_0/ab_report.py pairs.jsonl
```
