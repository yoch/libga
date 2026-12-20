# Libga — Hard, Quality-First and Expensive-Evaluation Benchmark Report

> Reference run: `include/` at `91fe959b` (V8.3), Apple M5 Pro, macOS 27.2.1 arm64, Apple clang version 21.0.0 (clang-2100.5.3.3), `-O3 -DNDEBUG`, 2026-12-20. Tracks 1A/1B/2 use fixed evaluation budgets and are deterministic; Track 3 runs at equal wall-clock time (0.40 s) and depends on the machine.

This suite complements the historical benchmarks (mostly raw speed on cheap functions) by putting **sample efficiency** and **solution quality** first:
- **Track 1A**: hard continuous black-box problems under very tight budgets (100–250 evaluations, 9 seeds), including a real RK4 physics simulation (`ODE-DuffingVdP-8D`), a rotated CEC-style hybrid (12D), a rotated Rosenbrock (20D), and noisy Hartmann-6 ($\sigma=0.05$ and $0.10$, scored on the true noiseless function).
- **Track 1B**: non-separable 30D problems at a medium budget (5,000 evaluations, 7 seeds): `LShade` vs `SepCmaEs` vs `CovCmaEs` vs `CovCmaEs+Powell`.
- **Track 2**: tightly constrained (`WeldedBeam-4D`, `NarrowCorridor-8D`) and disconnected non-convex multi-objective (`RotZDT3-10D`) problems under tight budgets (120–160 evaluations, 9 seeds).
- **Track 3**: hard structured combinatorial problems at equal wall-clock time (0.40 s, 7 seeds): frustrated modular partial weighted MAX-SAT (500 vars), grid-structured QAP (60) and asymmetric real-valued QAP (50), strongly clustered TSP (1,000 cities with a proven Held-Karp lower bound, and 2,200 cities).

## Track 1A — Expensive Continuous Black-Box (Fixed Budget 100–250 Evals, 9 Seeds)

### ODE-DuffingVdP-8D (budget = 120 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BayesOpt+Powell** | 0.0270 | [0.0134 ; 0.0398] | 0.0079 | 0.0785 | 7.95 | 0.66% | 0.066% |
| SurrogateLShade | 0.0305 | [0.0114 ; 0.0474] | 0.0052 | 0.0547 | 1.32 | 0.11% | 0.011% |
| BayesOpt | 0.0331 | [0.0195 ; 0.0446] | 0.0139 | 0.0785 | 13.11 | 1.08% | 0.109% |
| SepCmaEs | 0.0421 | [0.0275 ; 0.0555] | 0.0240 | 0.0840 | 0.55 | 0.05% | 0.005% |
| SurrogateSepCmaEs | 0.0528 | [0.0465 ; 0.0732] | 0.0072 | 0.0736 | 1.05 | 0.09% | 0.009% |
| CovCmaEs | 0.0541 | [0.0414 ; 0.0794] | 0.0134 | 0.1190 | 0.55 | 0.05% | 0.005% |
| LShade | 0.0835 | [0.0665 ; 0.1132] | 0.0434 | 0.1359 | 0.53 | 0.04% | 0.004% |

### CEC-RotHybrid-12D (budget = 180 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BayesOpt+Powell** | 256.62 | [168.91 ; 326.11] | 124.33 | 896.97 | 22.29 | 1.22% | 0.124% |
| BayesOpt | 460.40 | [302.30 ; 786.40] | 195.38 | 896.97 | 33.97 | 1.85% | 0.188% |
| SurrogateSepCmaEs | 1,015.5 | [785.20 ; 1,332.4] | 506.04 | 4,596.5 | 1.40 | 0.08% | 0.008% |
| SurrogateLShade | 1,092.7 | [880.80 ; 1,442.2] | 544.75 | 8,288.6 | 2.18 | 0.12% | 0.012% |
| CovCmaEs | 3,716.7 | [3,079.5 ; 4,953.2] | 2,100.9 | 6,950.4 | 0.20 | 0.01% | 0.001% |
| SepCmaEs | 4,549.1 | [2,617.8 ; 5,009.8] | 816.85 | 8,259.0 | 0.06 | 0.00% | 0.000% |
| LShade | 17,690.1 | [14,061.6 ; 19,697.3] | 2,355.9 | 22,109.2 | 0.03 | 0.00% | 0.000% |

### RotRosenbrock-20D (budget = 250 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BayesOpt+Powell** | 314.14 | [259.89 ; 666.73] | 77.85 | 4,181.7 | 49.21 | 1.93% | 0.196% |
| BayesOpt | 325.11 | [228.05 ; 607.85] | 80.25 | 4,181.7 | 68.97 | 2.68% | 0.275% |
| SurrogateSepCmaEs | 456.39 | [318.31 ; 713.71] | 236.59 | 6,273.4 | 2.37 | 0.09% | 0.009% |
| SurrogateLShade | 1,165.6 | [1,095.4 ; 1,266.4] | 642.78 | 31,705.6 | 4.42 | 0.18% | 0.018% |
| SepCmaEs | 2,872.9 | [2,324.8 ; 3,105.4] | 1,271.1 | 19,267.0 | 0.14 | 0.01% | 0.001% |
| CovCmaEs | 3,087.4 | [2,111.7 ; 4,960.3] | 1,042.2 | 14,172.9 | 0.89 | 0.04% | 0.004% |
| LShade | 65,157.4 | [45,083.1 ; 74,427.7] | 37,281.7 | 1.087e+05 | 0.06 | 0.00% | 0.000% |

### NoisyHartmann6 (budget = 100 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SurrogateSepCmaEs** | -3.2110 | [-3.2352 ; -3.0888] | -3.2820 | -2.8969 | 0.35 | 0.03% | 0.003% |
| BayesOpt(noisy) | -3.2016 | [-3.2609 ; -2.9494] | -3.3052 | -2.9908 | 7.17 | 0.71% | 0.072% |
| SurrogateLShade | -3.1936 | [-3.2408 ; -3.1214] | -3.2872 | -2.3808 | 0.39 | 0.04% | 0.004% |
| SepCmaEs | -3.0606 | [-3.1276 ; -3.0110] | -3.1446 | -2.2633 | 0.02 | 0.00% | 0.000% |
| BayesOpt | -3.0513 | [-3.1589 ; -3.0227] | -3.2114 | -3.0426 | 7.21 | 0.72% | 0.072% |
| BayesOpt+Powell | -3.0513 | [-3.1589 ; -3.0415] | -3.2265 | -3.0426 | 4.43 | 0.44% | 0.044% |
| CovCmaEs | -2.8971 | [-3.0738 ; -2.7269] | -3.2132 | -2.5205 | 0.03 | 0.00% | 0.000% |
| LShade | -2.2405 | [-2.3309 ; -1.9562] | -2.8185 | -1.7108 | 0.01 | 0.00% | 0.000% |

### NoisyHartmann6-HighNoise (budget = 100 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SurrogateSepCmaEs** | -3.1833 | [-3.2284 ; -3.1388] | -3.2640 | -2.8864 | 0.35 | 0.04% | 0.004% |
| BayesOpt(noisy) | -3.1247 | [-3.1725 ; -3.1104] | -3.2706 | -3.0616 | 7.17 | 0.71% | 0.072% |
| SurrogateLShade | -3.0865 | [-3.2270 ; -2.9626] | -3.2432 | -2.4776 | 0.38 | 0.04% | 0.004% |
| BayesOpt | -3.0271 | [-3.0989 ; -2.9104] | -3.2725 | -2.9508 | 7.24 | 0.72% | 0.072% |
| BayesOpt+Powell | -3.0271 | [-3.0517 ; -2.9104] | -3.2154 | -2.9508 | 4.46 | 0.44% | 0.045% |
| SepCmaEs | -3.0094 | [-3.0440 ; -2.8920] | -3.1606 | -2.3795 | 0.02 | 0.00% | 0.000% |
| CovCmaEs | -3.0040 | [-3.0412 ; -2.8830] | -3.1674 | -2.7927 | 0.03 | 0.00% | 0.000% |
| LShade | -2.3057 | [-2.3770 ; -1.9562] | -2.5624 | -1.7108 | 0.01 | 0.00% | 0.000% |

## Track 1B — Non-Separable 30D, Medium Budget (5,000 Evals, 7 Seeds)

### RotEllipsoid-30D (5,000 evals, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Time (ms) |
|---|---:|---:|---:|---:|---:|
| **CovCmaEs+Powell** | 2,940.7 | [2,389.9 ; 3,512.6] | 1,653.4 | 32,499.5 | 35.59 |
| CovCmaEs | 6,557.2 | [3,277.2 ; 6,874.4] | 2,839.7 | 32,499.5 | 44.23 |
| LShade | 7,850.0 | [5,296.5 ; 9,887.8] | 4,241.6 | 4.719e+05 | 2.18 |
| SepCmaEs | 11,743.8 | [8,172.7 ; 17,203.4] | 4,815.7 | 29,034.6 | 4.06 |

### RotRosenbrock-30D (5,000 evals, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Time (ms) |
|---|---:|---:|---:|---:|---:|
| **CovCmaEs+Powell** | 24.51 | [23.89 ; 25.95] | 21.95 | 28.52 | 34.89 |
| CovCmaEs | 25.74 | [24.07 ; 26.53] | 22.82 | 28.52 | 43.60 |
| SepCmaEs | 27.44 | [26.25 ; 28.33] | 25.56 | 28.69 | 3.59 |
| LShade | 66.71 | [60.87 ; 80.26] | 47.22 | 5,809.0 | 1.80 |

## Track 2 — Expensive Constrained & Multi-Objective Optimization (120–160 Evals, 9 Seeds)

### Constrained Problems (Feasibility Rate & Feasible Quality)

| Problem | Budget | Solver | Feasible | Feasible median (↓) | Feasible IQR | Best feasible | Wall time (ms) |
|---|---:|---|---:|---:|---:|---:|---:|
| WeldedBeam-4D | 120 | ConstrainedLShade | 9/9 (100%) | 3.0756 | [2.3020 ; 3.4568] | 2.1486 | 0.02 |
| WeldedBeam-4D | 120 | ConstrainedBayesOpt | 9/9 (100%) | 1.7674 | [1.7399 ; 1.9116] | 1.7328 | 83.09 |
| NarrowCorridor-8D | 150 | ConstrainedLShade | 4/9 (44%) | 120.21 | [100.91 ; 128.33] | 65.52 | 0.02 |
| NarrowCorridor-8D | 150 | ConstrainedBayesOpt | 9/9 (100%) | 3.2319 | [3.2088 ; 3.2483] | 3.2013 | 79.44 |

### Disconnected Non-Convex Multi-Objective Problem: RotZDT3-10D (160 Evals, 9 Seeds)

| Solver | Median hypervolume (↑) | IQR [Q25 ; Q75] | Best HV | Wall time (ms) | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|
| MoeaD | 3.9839 | [3.8188 ; 4.2221] | 4.5505 | 0.06 | 0.00% |
| SurrogateMoeaD | 4.3691 | [4.2712 ; 4.5510] | 4.6785 | 8.28 | 0.05% |

## Track 3 — Hard Structured Combinatorial (Quality at Equal Time 0.40 s, 7 Seeds)

### Hard-PWMaxSAT-500 (0.40 s/run, 7 seeds)

| Solver | Feasible | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs Best | Median work |
|---|---:|---:|---:|---:|---:|---:|
| **Engine(px=0)** | 7/7 | 1,588.0 | [1,588.0 ; 1,607.0] | 1,588.0 | +0.00% | 2,486,474 |
| Engine(px=8) | 7/7 | 1,588.0 | [1,588.0 ; 1,590.5] | 1,588.0 | +0.00% | 2,497,736 |
| ParallelIsland4T(px=8) | 7/7 | 1,588.0 | [1,588.0 ; 1,608.0] | 1,588.0 | +0.00% | 9,402,068 |
| IslandEngine(px=8) | 7/7 | 1,593.0 | [1,588.0 ; 1,606.0] | 1,588.0 | +0.31% | 2,455,333 |

### Hard-QAP-Grid60 (0.40 s/run, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs Best | Median work |
|---|---:|---:|---:|---:|---:|
| **ParallelIsland4T(BLS=8)** | 34,578.0 | [34,495.0 ; 34,708.0] | 34,396.0 | +1.41% | 35,264,162 |
| Engine(BLS=8) | 35,030.0 | [34,747.0 ; 35,280.0] | 34,096.0 | +2.74% | 9,189,216 |
| Engine(Tabu) | 35,118.0 | [34,617.0 ; 35,530.0] | 34,472.0 | +3.00% | 71,210,176 |

### Hard-QAP-AsymReal50 (0.40 s/run, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs Best | Median work |
|---|---:|---:|---:|---:|---:|
| **ParallelIsland4T(BLS=8)** | 1.617e+05 | [1.605e+05 ; 1.625e+05] | 1.595e+05 | +2.02% | 31,478,006 |
| Engine(Tabu) | 1.627e+05 | [1.599e+05 ; 1.653e+05] | 1.585e+05 | +2.63% | 55,926,513 |
| Engine(BLS=8) | 1.633e+05 | [1.626e+05 ; 1.645e+05] | 1.608e+05 | +3.05% | 8,081,253 |

### Hard-TSP-Clustered1000 (0.40 s/run, 7 seeds, proven HK LB = 63039.6)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs HK LB | Median work |
|---|---:|---:|---:|---:|---:|
| **ParallelIsland4T(SparseAlpha)** | 77,211.0 | [77,204.9 ; 77,217.8] | 77,202.0 | +22.48% | 126,616,799 |
| IslandEngine(SparseAlpha) | 77,290.7 | [77,249.4 ; 77,317.4] | 77,217.6 | +22.61% | 31,462,878 |
| Engine(SparseAlpha) | 77,330.5 | [77,256.6 ; 77,625.5] | 77,240.9 | +22.67% | 31,378,887 |
| Engine(Default) | 77,488.2 | [77,354.4 ; 77,722.9] | 77,244.1 | +22.92% | 31,355,056 |

### Hard-TSP-MultiScale2200 (0.40 s/run, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs Best | Median work |
|---|---:|---:|---:|---:|---:|
| **ParallelIsland4T(SparseAlpha)** | 1.120e+05 | [1.115e+05 ; 1.121e+05] | 1.112e+05 | +0.68% | 105,772,316 |
| Engine(SparseAlpha) | 1.121e+05 | [1.117e+05 ; 1.128e+05] | 1.114e+05 | +0.81% | 25,464,396 |
| Engine(Default) | 1.135e+05 | [1.130e+05 ; 1.141e+05] | 1.126e+05 | +2.01% | 36,501,495 |
| IslandEngine(SparseAlpha) | 1.138e+05 | [1.133e+05 ; 1.144e+05] | 1.124e+05 | +2.37% | 25,373,982 |

