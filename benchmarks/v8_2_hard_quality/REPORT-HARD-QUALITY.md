# Libga — Hard, Quality-First and Expensive-Evaluation Benchmark Report

> Reference run: `include/` at `a1cd46bc` (V9.0), Apple M5 Pro, macOS 27.2.1 arm64, Apple clang version 21.0.0 (clang-2100.5.3.3), `-O3 -DNDEBUG`, 2026-12-20. Tracks 1A/1B/2 use fixed evaluation budgets and are deterministic; Track 3 runs at equal wall-clock time (0.40 s) and depends on the machine.

This suite complements the historical benchmarks (mostly raw speed on cheap functions) by putting **sample efficiency** and **solution quality** first:
- **Track 1A**: hard continuous black-box problems under very tight budgets (100–250 evaluations, 9 seeds), including a real RK4 physics simulation (`ODE-DuffingVdP-8D`), a rotated CEC-style hybrid (12D), a rotated Rosenbrock (20D), and noisy Hartmann-6 ($\sigma=0.05$ and $0.10$, scored on the true noiseless function).
- **Track 1B**: non-separable 30D problems at a medium budget (5,000 evaluations, 7 seeds): `LShade` vs `SepCmaEs` vs `CovCmaEs` vs `CovCmaEs+Powell`.
- **Track 2**: tightly constrained (`WeldedBeam-4D`, `NarrowCorridor-8D`) and disconnected non-convex multi-objective (`RotZDT3-10D`) problems under tight budgets (120–160 evaluations, 9 seeds).
- **Track 3**: hard structured combinatorial problems at equal wall-clock time (0.40 s, 7 seeds): frustrated modular partial weighted MAX-SAT (500 vars), grid-structured QAP (60) and asymmetric real-valued QAP (50), strongly clustered TSP (1,000 cities with a proven Held-Karp lower bound, and 2,200 cities).

## Track 1A — Expensive Continuous Black-Box (Fixed Budget 100–250 Evals, 9 Seeds)

### ODE-DuffingVdP-8D (budget = 120 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BayesOpt+Powell** | 0.0226 | [0.0098 ; 0.0582] | 0.0070 | 0.0480 | 8.91 | 0.74% | 0.074% |
| BayesOpt | 0.0290 | [0.0117 ; 0.0414] | 0.0096 | 0.0480 | 14.64 | 1.21% | 0.122% |
| SurrogateLShade | 0.0305 | [0.0114 ; 0.0474] | 0.0052 | 0.0547 | 1.34 | 0.11% | 0.011% |
| SepCmaEs | 0.0421 | [0.0275 ; 0.0555] | 0.0240 | 0.0840 | 0.55 | 0.05% | 0.005% |
| SurrogateSepCmaEs | 0.0528 | [0.0465 ; 0.0732] | 0.0072 | 0.0736 | 1.03 | 0.09% | 0.009% |
| CovCmaEs | 0.0541 | [0.0414 ; 0.0794] | 0.0134 | 0.1190 | 0.58 | 0.05% | 0.005% |
| LShade | 0.0835 | [0.0665 ; 0.1132] | 0.0434 | 0.1359 | 0.52 | 0.04% | 0.004% |

### CEC-RotHybrid-12D (budget = 180 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BayesOpt+Powell** | 283.52 | [264.68 ; 412.23] | 185.10 | 1,333.1 | 24.82 | 1.36% | 0.138% |
| BayesOpt | 496.68 | [419.92 ; 522.73] | 321.81 | 1,333.1 | 37.53 | 2.04% | 0.208% |
| SurrogateSepCmaEs | 1,015.5 | [785.20 ; 1,332.4] | 506.04 | 4,596.5 | 1.40 | 0.08% | 0.008% |
| SurrogateLShade | 1,092.7 | [880.80 ; 1,442.2] | 544.75 | 8,288.6 | 2.18 | 0.12% | 0.012% |
| CovCmaEs | 3,716.7 | [3,079.5 ; 4,953.2] | 2,100.9 | 6,950.4 | 0.20 | 0.01% | 0.001% |
| SepCmaEs | 4,549.1 | [2,617.8 ; 5,009.8] | 816.85 | 8,259.0 | 0.06 | 0.00% | 0.000% |
| LShade | 17,690.1 | [14,061.6 ; 19,697.3] | 2,355.9 | 22,109.2 | 0.03 | 0.00% | 0.000% |

### RotRosenbrock-20D (budget = 250 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BayesOpt** | 347.40 | [181.49 ; 603.71] | 65.64 | 3,610.1 | 75.39 | 2.93% | 0.301% |
| BayesOpt+Powell | 397.69 | [253.72 ; 616.53] | 75.16 | 3,610.1 | 53.92 | 2.11% | 0.215% |
| SurrogateSepCmaEs | 456.39 | [318.31 ; 713.71] | 236.59 | 6,273.4 | 2.36 | 0.09% | 0.009% |
| SurrogateLShade | 1,165.6 | [1,095.4 ; 1,266.4] | 642.78 | 31,705.6 | 4.44 | 0.18% | 0.018% |
| SepCmaEs | 2,872.9 | [2,324.8 ; 3,105.4] | 1,271.1 | 19,267.0 | 0.14 | 0.01% | 0.001% |
| CovCmaEs | 3,087.4 | [2,111.7 ; 4,960.3] | 1,042.2 | 14,172.9 | 0.90 | 0.04% | 0.004% |
| LShade | 65,157.4 | [45,083.1 ; 74,427.7] | 37,281.7 | 1.087e+05 | 0.06 | 0.00% | 0.000% |

### NoisyHartmann6 (budget = 100 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SurrogateSepCmaEs** | -3.2110 | [-3.2352 ; -3.0888] | -3.2820 | -2.8969 | 0.38 | 0.04% | 0.004% |
| BayesOpt(noisy) | -3.1971 | [-3.2710 ; -2.9381] | -3.3080 | -2.9308 | 7.39 | 0.73% | 0.074% |
| SurrogateLShade | -3.1936 | [-3.2408 ; -3.1214] | -3.2872 | -2.3808 | 0.39 | 0.04% | 0.004% |
| SepCmaEs | -3.0606 | [-3.1276 ; -3.0110] | -3.1446 | -2.2633 | 0.02 | 0.00% | 0.000% |
| BayesOpt | -3.0137 | [-3.1362 ; -2.9813] | -3.2918 | -2.9093 | 8.32 | 0.83% | 0.083% |
| BayesOpt+Powell | -3.0008 | [-3.0899 ; -2.9528] | -3.2921 | -2.9093 | 5.17 | 0.51% | 0.052% |
| CovCmaEs | -2.8971 | [-3.0738 ; -2.7269] | -3.2132 | -2.5205 | 0.03 | 0.00% | 0.000% |
| LShade | -2.2405 | [-2.3309 ; -1.9562] | -2.8185 | -1.7108 | 0.01 | 0.00% | 0.000% |

### NoisyHartmann6-HighNoise (budget = 100 evals, 9 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Wall time (ms) | Solver share @ $t_{eval}=10\text{ ms}$ | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SurrogateSepCmaEs** | -3.1833 | [-3.2284 ; -3.1388] | -3.2640 | -2.8864 | 0.36 | 0.04% | 0.004% |
| BayesOpt(noisy) | -3.1114 | [-3.1460 ; -3.1053] | -3.2440 | -3.0261 | 7.40 | 0.73% | 0.074% |
| SurrogateLShade | -3.0865 | [-3.2270 ; -2.9626] | -3.2432 | -2.4776 | 0.39 | 0.04% | 0.004% |
| BayesOpt | -3.0551 | [-3.0849 ; -2.9805] | -3.2665 | -3.0605 | 8.31 | 0.82% | 0.083% |
| BayesOpt+Powell | -3.0382 | [-3.0849 ; -2.9805] | -3.2665 | -3.0605 | 5.16 | 0.51% | 0.052% |
| SepCmaEs | -3.0094 | [-3.0440 ; -2.8920] | -3.1606 | -2.3795 | 0.02 | 0.00% | 0.000% |
| CovCmaEs | -3.0040 | [-3.0412 ; -2.8830] | -3.1674 | -2.7927 | 0.03 | 0.00% | 0.000% |
| LShade | -2.3057 | [-2.3770 ; -1.9562] | -2.5624 | -1.7108 | 0.01 | 0.00% | 0.000% |

## Track 1B — Non-Separable 30D, Medium Budget (5,000 Evals, 7 Seeds)

### RotEllipsoid-30D (5,000 evals, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Time (ms) |
|---|---:|---:|---:|---:|---:|
| **CovCmaEs+Powell** | 2,940.7 | [2,389.9 ; 3,512.6] | 1,653.4 | 32,499.5 | 35.94 |
| CovCmaEs | 6,557.2 | [3,277.2 ; 6,874.4] | 2,839.7 | 32,499.5 | 44.85 |
| LShade | 7,850.0 | [5,296.5 ; 9,887.8] | 4,241.6 | 4.719e+05 | 2.19 |
| SepCmaEs | 11,743.8 | [8,172.7 ; 17,203.4] | 4,815.7 | 29,034.6 | 4.08 |

### RotRosenbrock-30D (5,000 evals, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Anytime @50% | Time (ms) |
|---|---:|---:|---:|---:|---:|
| **CovCmaEs+Powell** | 24.51 | [23.89 ; 25.95] | 21.95 | 28.52 | 35.48 |
| CovCmaEs | 25.74 | [24.07 ; 26.53] | 22.82 | 28.52 | 44.19 |
| SepCmaEs | 27.44 | [26.25 ; 28.33] | 25.56 | 28.69 | 3.69 |
| LShade | 66.71 | [60.87 ; 80.26] | 47.22 | 5,809.0 | 1.80 |

## Track 2 — Expensive Constrained & Multi-Objective Optimization (120–160 Evals, 9 Seeds)

### Constrained Problems (Feasibility Rate & Feasible Quality)

| Problem | Budget | Solver | Feasible | Feasible median (↓) | Feasible IQR | Best feasible | Wall time (ms) |
|---|---:|---|---:|---:|---:|---:|---:|
| WeldedBeam-4D | 120 | ConstrainedLShade | 9/9 (100%) | 3.0756 | [2.3020 ; 3.4568] | 2.1486 | 0.02 |
| WeldedBeam-4D | 120 | ConstrainedBayesOpt | 9/9 (100%) | 1.7581 | [1.7453 ; 1.7680] | 1.7329 | 94.88 |
| NarrowCorridor-8D | 150 | ConstrainedLShade | 4/9 (44%) | 120.21 | [100.91 ; 128.33] | 65.52 | 0.02 |
| NarrowCorridor-8D | 150 | ConstrainedBayesOpt | 9/9 (100%) | 3.2325 | [3.2239 ; 3.2353] | 3.2075 | 86.86 |

### Disconnected Non-Convex Multi-Objective Problem: RotZDT3-10D (160 Evals, 9 Seeds)

| Solver | Median hypervolume (↑) | IQR [Q25 ; Q75] | Best HV | Wall time (ms) | Solver share @ $t_{eval}=100\text{ ms}$ |
|---|---:|---:|---:|---:|---:|
| MoeaD | 3.9839 | [3.8188 ; 4.2221] | 4.5505 | 0.05 | 0.00% |
| SurrogateMoeaD | 4.3691 | [4.2712 ; 4.5510] | 4.6785 | 8.89 | 0.06% |

## Track 3 — Hard Structured Combinatorial (Quality at Equal Time 0.40 s, 7 Seeds)

### Hard-PWMaxSAT-500 (0.40 s/run, 7 seeds)

| Solver | Feasible | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs Best | Median work |
|---|---:|---:|---:|---:|---:|---:|
| **Engine(px=0)** | 7/7 | 1,588.0 | [1,588.0 ; 1,607.0] | 1,588.0 | +0.00% | 2,465,382 |
| Engine(px=8) | 7/7 | 1,588.0 | [1,588.0 ; 1,590.5] | 1,588.0 | +0.00% | 2,476,578 |
| ParallelIsland4T(px=8) | 7/7 | 1,588.0 | [1,588.0 ; 1,598.0] | 1,588.0 | +0.00% | 9,585,731 |
| IslandEngine(px=8) | 7/7 | 1,593.0 | [1,588.0 ; 1,606.0] | 1,588.0 | +0.31% | 2,420,378 |

### Hard-QAP-Grid60 (0.40 s/run, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs Best | Median work |
|---|---:|---:|---:|---:|---:|
| **ParallelIsland4T(BLS=8)** | 34,532.0 | [34,420.0 ; 34,564.0] | 34,228.0 | +1.28% | 35,131,751 |
| Engine(BLS=8) | 35,030.0 | [34,747.0 ; 35,280.0] | 34,096.0 | +2.74% | 9,052,096 |
| Engine(Tabu) | 35,118.0 | [34,617.0 ; 35,530.0] | 34,472.0 | +3.00% | 70,419,799 |

### Hard-QAP-AsymReal50 (0.40 s/run, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs Best | Median work |
|---|---:|---:|---:|---:|---:|
| **ParallelIsland4T(BLS=8)** | 1.612e+05 | [1.609e+05 ; 1.630e+05] | 1.590e+05 | +1.70% | 33,435,971 |
| Engine(Tabu) | 1.627e+05 | [1.599e+05 ; 1.653e+05] | 1.585e+05 | +2.63% | 58,641,664 |
| Engine(BLS=8) | 1.633e+05 | [1.626e+05 ; 1.645e+05] | 1.608e+05 | +3.05% | 8,483,852 |

### Hard-TSP-Clustered1000 (0.40 s/run, 7 seeds, proven HK LB = 64152.3)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs HK LB | Median work |
|---|---:|---:|---:|---:|---:|
| **ParallelIsland4T(SparseAlpha)** | 77,211.1 | [77,208.2 ; 77,224.7] | 77,202.0 | +20.36% | 124,343,045 |
| IslandEngine(SparseAlpha) | 77,286.9 | [77,256.5 ; 77,317.4] | 77,217.6 | +20.47% | 30,987,653 |
| Engine(SparseAlpha) | 77,337.4 | [77,273.0 ; 77,625.5] | 77,252.0 | +20.55% | 30,598,744 |
| Engine(Default) | 77,361.1 | [77,293.8 ; 77,400.2] | 77,270.4 | +20.59% | 30,585,313 |

### Hard-TSP-MultiScale2200 (0.40 s/run, 7 seeds)

| Solver | Median (↓) | IQR [Q25 ; Q75] | Best | Gap vs Best | Median work |
|---|---:|---:|---:|---:|---:|
| **Engine(SparseAlpha)** | 1.121e+05 | [1.118e+05 ; 1.128e+05] | 1.114e+05 | +0.85% | 25,033,617 |
| ParallelIsland4T(SparseAlpha) | 1.121e+05 | [1.112e+05 ; 1.126e+05] | 1.112e+05 | +0.87% | 106,194,653 |
| Engine(Default) | 1.135e+05 | [1.130e+05 ; 1.141e+05] | 1.126e+05 | +2.05% | 35,516,672 |
| IslandEngine(SparseAlpha) | 1.140e+05 | [1.133e+05 ; 1.143e+05] | 1.124e+05 | +2.50% | 25,012,346 |

