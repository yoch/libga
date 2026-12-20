# Two-parent SBX for surrogate-assisted MOEA/D

Set `SurrogateMoeadConfig.sbx_only = True` in Python or `cfg.sbx_only = true` in C++.
This draws two distinct parent indices from the existing mating pool, applies SBX
with probability 0.5 per coordinate, and uses polynomial mutation with probability
`max(mut_prob, 1/n)` without forcing an extra coordinate. DE parameters have no
effect in this mode. The default keeps the mixed DE/SBX generator.

## Results

[Raw runs](mo.jsonl) include build digests, versions, IGD+, hypervolume and front size.
The table reports median IGD+ (lower is better) on all nondominated evaluations.
W/T/L pairs SBX with the default surrogate solver by seed, using unrounded scores.
The two pymoo columns use version 0.6.2.

| Problem | SA default | SA SBX | libga MOEA/D | pymoo NSGA-II | pymoo MOEA/D | W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| DTLZ1-8D-3obj | 42.142 | 31.1657 | 42.4155 | 57.3105 | 24.6799 | 19/0/1 |
| DTLZ2-8D-3obj | 0.0908442 | 0.0961196 | 0.228798 | 0.207642 | 0.204214 | 6/0/14 |
| DTLZ3-8D-3obj | 110.638 | 80.7575 | 144.269 | 134.514 | 68.8306 | 14/0/6 |
| WFG4-8D | 0.133392 | 0.170053 | 0.41606 | 0.276639 | 0.391152 | 5/0/15 |
| WFG9-8D | 0.208374 | 0.207306 | 0.357099 | 0.28995 | 0.361619 | 10/0/10 |
| ZDT1-8D | 0.338744 | 0.438217 | 0.909669 | 0.704078 | 0.995108 | 7/0/13 |
| ZDT2-8D | 0.335017 | 0.335017 | 1.47192 | 1.33606 | 1.48189 | 1/11/8 |
| ZDT3-8D | 0.424234 | 0.532054 | 0.752983 | 0.717209 | 0.859543 | 9/0/11 |

SBX reduced the median by 26% on DTLZ1 and 27% on DTLZ3. Both still favor
pymoo MOEA/D. Hypervolume is often zero at this budget on these two problems.
DTLZ2, WFG4, ZDT1 and ZDT3 favor the mixed generator, so SBX stays opt-in.

## Protocol

Each of the 800 runs used exactly 200 objective calls in eight dimensions.
The [realistic runner](../realistic/run.py) defines reference fronts, clipping,
and the evaluation cutoff, including incomplete pymoo generations. Seeds 11–30
were separate from the exploratory seeds 1–10. The problems were already known
during development. These are descriptive results at one budget, with no
claim of statistical significance or wall-time advantage.

With the candidate wheel installed, run from the repository root in a fresh output file.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/v9_1/compare_mo.py candidate.jsonl
```

To check compatibility, install the wheel built from main at `4da548d` in a
second environment and run the same script with `baseline.jsonl --baseline`.
For both default libga solvers, IGD+, hypervolume and front size matched
exactly on all 320 shared (problem, solver, seed) keys.
