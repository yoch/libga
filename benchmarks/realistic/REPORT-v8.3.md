# libga — Realistic comparison against specialised solvers

> Reference run: macOS-27.2.1-arm64-arm-64bit, Python 3.12.16, harness at `bf0488b`. Packages: botorch 0.18.1, cma 4.6.0, elkai 2.0.1, gpytorch 1.15.2, greenlet 3.5.6, libga 8.1.0, nevergrad 1.0.12, numpy 2.5.5, optuna 5.1.0, pymoo 0.6.2, pyvrp 0.14.1, scikit-learn 1.10.0, scipy 1.18.1, torch 2.16.0.

Historical exception — 21 constrained runs used 146–149 distinct evaluations.

Settings and exceptions are documented in the runner. Routing solutions are checked by the harness. Routing tracks run at **equal wall-clock time on one thread**: the competitor runs first, and libga targets the time the competitor actually used. Continuous tracks use a **fixed budget of evaluations**; the recommended point is the best observed point for every solver, scored on the true (noise-free) objective. See [README.md](README.md) for the method and its limits.

## Track 1 — TSP vs LKH-3 (TSPLIB, 442–13,509 cities)

| Instance | n | Time (s) | lkh3 median gap | libga_tsp median gap | libga_tsp best gap | libga_tsp W/T/L vs lkh3 | Seeds | No tour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pcb442` | 442 | 0.5 | +0.00% | +0.06% | +0.00% | 0/2/3 | 5 | 0 |
| `pcb442` | 442 | 2 | +0.00% | +0.00% | +0.00% | 0/5/0 | 5 | 0 |
| `rat783` | 783 | 0.5 | +0.00% | +0.43% | +0.14% | 0/0/5 | 5 | 0 |
| `rat783` | 783 | 2 | +0.00% | +0.24% | +0.22% | 0/0/5 | 5 | 0 |
| `pr1002` | 1,002 | 2 | +0.00% | +0.14% | +0.00% | 0/1/4 | 5 | 0 |
| `pr1002` | 1,002 | 10 | +0.00% | +0.00% | +0.00% | 0/4/1 | 5 | 0 |
| `pcb1173` | 1,173 | 2 | +0.01% | +0.38% | +0.04% | 0/0/5 | 5 | 0 |
| `pcb1173` | 1,173 | 10 | +0.00% | +0.01% | +0.00% | 0/1/4 | 5 | 0 |
| `d1291` | 1,291 | 2 | +0.10% | +0.00% | +0.00% | 4/1/0 | 5 | 0 |
| `d1291` | 1,291 | 10 | +0.00% | +0.00% | +0.00% | 0/3/2 | 5 | 0 |
| `fl1577` | 1,577 | 2 | +0.13% | +0.84% | +0.06% | 2/0/3 | 5 | 0 |
| `fl1577` | 1,577 | 10 | +0.06% | +0.02% | +0.00% | 3/0/2 | 5 | 0 |
| `pr2392` | 2,392 | 5 | +0.00% | +0.73% | +0.52% | 0/0/5 | 5 | 0 |
| `pr2392` | 2,392 | 20 | +0.00% | +0.40% | +0.14% | 0/0/5 | 5 | 0 |
| `rl5915` | 5,915 | 30 | +0.03% | +0.35% | +0.33% | 0/0/3 | 3 | 0 |
| `rl5915` | 5,915 | 120 | +0.01% | +0.16% | +0.07% | 0/0/3 | 3 | 0 |
| `usa13509` | 13,509 | 120 | +0.02% | +0.72% | +0.63% | 0/0/3 | 3 | 0 |

Gap to the proven optimum. W/T/L: paired seeds where libga_tsp is better / equal / worse. Overall: **9 wins, 17 ties, 53 losses**.

## Track 2 — CVRP vs PyVRP / ILS (CVRPLIB set X, 147–1,000 customers)

| Instance | n | Time (s) | pyvrp_ils median gap | libga_cvrp median gap | libga_cvrp best gap | libga_cvrp W/T/L vs pyvrp_ils | Seeds | No tour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `X-n148-k46` | 147 | 5 | +0.26% | +0.00% | +0.00% | 2/0/1 | 3 | 0 |
| `X-n148-k46` | 147 | 30 | +0.26% | +0.00% | +0.00% | 2/0/1 | 3 | 0 |
| `X-n195-k51` | 194 | 5 | +0.33% | +0.44% | +0.13% | 1/0/2 | 3 | 0 |
| `X-n195-k51` | 194 | 30 | +0.28% | +0.10% | +0.03% | 3/0/0 | 3 | 0 |
| `X-n242-k48` | 241 | 5 | +0.49% | +0.73% | +0.57% | 0/0/3 | 3 | 0 |
| `X-n242-k48` | 241 | 30 | +0.21% | +0.51% | +0.45% | 0/0/3 | 3 | 0 |
| `X-n289-k60` | 288 | 5 | +1.02% | +1.31% | +0.96% | 1/0/2 | 3 | 0 |
| `X-n289-k60` | 288 | 30 | +0.65% | +1.05% | +0.77% | 0/0/3 | 3 | 0 |
| `X-n336-k84` | 335 | 5 | +1.23% | +1.66% | +1.55% | 0/0/3 | 3 | 0 |
| `X-n336-k84` | 335 | 30 | +0.55% | +1.54% | +0.95% | 0/0/3 | 3 | 0 |
| `X-n420-k130` | 419 | 5 | +0.43% | +0.91% | +0.60% | 0/0/3 | 3 | 0 |
| `X-n420-k130` | 419 | 30 | +0.10% | +0.66% | +0.65% | 0/0/3 | 3 | 0 |
| `X-n524-k153` | 523 | 5 | +1.74% | +1.96% | +1.90% | 0/0/3 | 3 | 0 |
| `X-n524-k153` | 523 | 30 | +0.93% | +1.37% | +1.03% | 0/0/3 | 3 | 0 |
| `X-n655-k131` | 654 | 5 | +0.20% | +0.22% | +0.19% | 2/0/1 | 3 | 0 |
| `X-n655-k131` | 654 | 30 | +0.09% | +0.07% | +0.07% | 2/0/1 | 3 | 0 |
| `X-n819-k171` | 818 | 5 | +2.13% | +1.90% | +1.89% | 3/0/0 | 3 | 0 |
| `X-n819-k171` | 818 | 30 | +0.72% | +1.51% | +1.46% | 0/0/3 | 3 | 0 |
| `X-n1001-k43` | 1,000 | 5 | +2.91% | +4.24% | +4.12% | 0/0/3 | 3 | 0 |
| `X-n1001-k43` | 1,000 | 30 | +1.37% | +3.20% | +2.97% | 0/0/3 | 3 | 0 |

Gap to the best known solution (BKS). W/T/L: paired seeds where libga_cvrp is better / equal / worse. Overall: **16 wins, 0 ties, 44 losses**.

## Track 3 — Expensive black-box optimization (fixed evaluations)

*Optimizer overhead* is the wall time minus the time spent in the objective. *Total @1 s/eval* is the projected run time if one evaluation took one second.

#### ODE-DuffingVdP-8D (120 evaluations, 10 seeds)

| Solver | Median (↓) | IQR | Best | Median @50% | Optimizer overhead (s) | Objective time (s) | Total @1 s/eval (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| botorch_logei | 0.0234 | [0.0181 ; 0.0270] | 0.0152 | 0.0346 | 25.330 | 0.04 | 145 |
| optuna_gp | 0.0250 | [0.0183 ; 0.0384] | 0.0118 | 0.0503 | 1.158 | 0.04 | 121 |
| **libga_sa_lshade** | 0.0270 | [0.0175 ; 0.0402] | 0.0066 | 0.0788 | 0.001 | 0.04 | 120 |
| optuna_tpe | 0.0411 | [0.0276 ; 0.0512] | 0.0177 | 0.0601 | 0.097 | 0.04 | 120 |
| **libga_sa_sepcma** | 0.0417 | [0.0224 ; 0.0593] | 0.0083 | 0.1431 | 0.001 | 0.04 | 120 |
| **libga_bo** | 0.0458 | [0.0314 ; 0.0744] | 0.0137 | 0.1354 | 0.013 | 0.04 | 120 |
| random | 0.1009 | [0.0740 ; 0.1442] | 0.0243 | 0.1682 | 0.000 | 0.04 | 120 |
| pycma | 0.1083 | [0.0376 ; 0.2502] | 0.0146 | 0.2433 | 0.005 | 0.04 | 120 |
| nevergrad | 1.4826 | [1.4826 ; 1.4826] | 1.4826 | 1.5678 | 0.049 | 0.04 | 120 |

#### NoisyHartmann6 (100 evaluations, 10 seeds)

| Solver | Median (↓) | IQR | Best | Median @50% | Optimizer overhead (s) | Objective time (s) | Total @1 s/eval (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| botorch_logei | -3.2025 | [-3.2349 ; -3.0984] | -3.2814 | -3.0179 | 7.181 | 0.00 | 107 |
| optuna_gp | -3.1922 | [-3.2730 ; -3.0476] | -3.2904 | -3.1286 | 0.748 | 0.00 | 101 |
| **libga_sa_lshade** | -3.1072 | [-3.1771 ; -3.0443] | -3.2440 | -2.5495 | 0.001 | 0.00 | 100 |
| **libga_sa_sepcma** | -3.0950 | [-3.1817 ; -3.0623] | -3.2566 | -2.8141 | 0.001 | 0.00 | 100 |
| optuna_tpe | -3.0872 | [-3.1888 ; -2.9820] | -3.1981 | -2.9490 | 0.063 | 0.00 | 100 |
| **libga_bo** | -3.0612 | [-3.1980 ; -2.8854] | -3.2572 | -2.9999 | 0.008 | 0.00 | 100 |
| nevergrad | -2.9994 | [-3.1254 ; -2.8059] | -3.2350 | -2.8618 | 0.033 | 0.00 | 100 |
| pycma | -2.6260 | [-2.9234 ; -2.1647] | -3.0525 | -1.7135 | 0.004 | 0.00 | 100 |
| random | -2.0081 | [-2.2558 ; -1.8779] | -2.7456 | -1.7926 | 0.000 | 0.00 | 100 |

#### RotRosenbrock-10D (150 evaluations, 10 seeds)

| Solver | Median (↓) | IQR | Best | Median @50% | Optimizer overhead (s) | Objective time (s) | Total @1 s/eval (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| nevergrad | 1.1051 | [1.1051 ; 1.1051] | 1.1051 | 40.0648 | 0.063 | 0.00 | 150 |
| **libga_bo** | 97.6255 | [73.2873 ; 482.1] | 47.2698 | 1,838.7 | 0.023 | 0.00 | 150 |
| **libga_sa_sepcma** | 356.0 | [214.8 ; 512.8] | 84.4177 | 6,607.9 | 0.001 | 0.00 | 150 |
| **libga_sa_lshade** | 365.4 | [142.7 ; 823.5] | 97.6721 | 15,731.6 | 0.002 | 0.00 | 150 |
| optuna_tpe | 1,124.2 | [559.6 ; 1,694.8] | 274.8 | 5,271.6 | 0.153 | 0.00 | 150 |
| botorch_logei | 1,855.3 | [1,629.5 ; 3,010.7] | 390.8 | 4,224.3 | 30.118 | 0.00 | 180 |
| optuna_gp | 4,836.0 | [1,331.6 ; 5,803.3] | 1,082.5 | 10,172.9 | 2.528 | 0.00 | 153 |
| pycma | 26,480.7 | [15,373.2 ; 29,760.0] | 3,437.6 | 34,951.0 | 0.006 | 0.00 | 150 |
| random | 42,727.3 | [38,352.2 ; 70,676.1] | 32,715.8 | 77,094.5 | 0.000 | 0.00 | 150 |

#### HGB-Tuning-6D (100 evaluations, 5 seeds)

| Solver | Median (↓) | IQR | Best | Median @50% | Optimizer overhead (s) | Objective time (s) | Total @1 s/eval (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| botorch_logei | 0.4571 | [0.4567 ; 0.4580] | 0.4564 | 0.4600 | 13.245 | 34.93 | 113 |
| **libga_sa_sepcma** | 0.4580 | [0.4578 ; 0.4582] | 0.4573 | 0.4608 | 0.001 | 34.52 | 100 |
| optuna_gp | 0.4581 | [0.4574 ; 0.4586] | 0.4559 | 0.4591 | 1.000 | 36.56 | 101 |
| **libga_bo** | 0.4581 | [0.4576 ; 0.4583] | 0.4568 | 0.4604 | 0.008 | 37.08 | 100 |
| optuna_tpe | 0.4590 | [0.4589 ; 0.4592] | 0.4586 | 0.4613 | 0.081 | 38.51 | 100 |
| **libga_sa_lshade** | 0.4597 | [0.4590 ; 0.4601] | 0.4589 | 0.4623 | 0.001 | 33.33 | 100 |
| random | 0.4628 | [0.4598 ; 0.4670] | 0.4591 | 0.4684 | 0.001 | 17.24 | 100 |
| pycma | 0.4629 | [0.4600 ; 0.4649] | 0.4593 | 0.4642 | 0.006 | 29.81 | 100 |
| nevergrad | 0.4647 | [0.4647 ; 0.4647] | 0.4647 | 0.4663 | 0.046 | 29.16 | 100 |

#### Mean rank of the median score across the problems (1 = best)

| Solver | Mean rank | Ranks |
|---|---:|---|
| botorch_logei | 2.25 | 1, 1, 6, 1 |
| optuna_gp | 3.50 | 2, 2, 7, 3 |
| **libga_sa_sepcma** | 3.50 | 5, 4, 3, 2 |
| **libga_sa_lshade** | 4.00 | 3, 3, 4, 6 |
| **libga_bo** | 4.50 | 6, 6, 2, 4 |
| optuna_tpe | 4.75 | 4, 5, 5, 5 |
| nevergrad | 6.50 | 9, 7, 1, 9 |
| random | 8.00 | 7, 9, 9, 7 |
| pycma | 8.00 | 8, 8, 8, 8 |

## Track 4 — Constrained engineering design (150 evaluations)

| Problem | Solver | Feasible | Median best feasible (↓) | Median gap to best known | Best | Wall (s) |
|---|---|---:|---:|---:|---:|---:|
| `spring` | **libga_cbo** | 10/10 | 0.0132 | +4.41% | 0.0127 | 0.088 |
| `spring` | scipy_cobyqa | 10/10 | 0.0179 | +41.45% | 0.0127 | 0.103 |
| `spring` | **libga_clshade** | 10/10 | 0.0192 | +51.64% | 0.0163 | 0.000 |
| `spring` | optuna_tpe | 10/10 | 0.0377 | +197.95% | 0.0245 | 0.081 |
| `spring` | random | 7/10 | 0.0495 | +291.07% | 0.0188 | 0.000 |
| `vessel` | **libga_cbo** | 10/10 | 6,220.1 | +5.69% | 5,962.2 | 0.092 |
| `vessel` | scipy_cobyqa | 10/10 | 6,491.4 | +10.30% | 5,895.6 | 0.104 |
| `vessel` | **libga_clshade** | 10/10 | 11,021.9 | +87.28% | 8,608.2 | 0.000 |
| `vessel` | optuna_tpe | 10/10 | 12,560.4 | +113.42% | 7,261.6 | 0.090 |
| `vessel` | random | 10/10 | 26,408.5 | +348.72% | 18,053.2 | 0.000 |
| `beam` | **libga_cbo** | 10/10 | 1.7512 | +1.53% | 1.7303 | 0.146 |
| `beam` | optuna_tpe | 10/10 | 2.5004 | +44.97% | 2.0354 | 0.096 |
| `beam` | **libga_clshade** | 10/10 | 2.8639 | +66.04% | 2.0238 | 0.001 |
| `beam` | random | 9/10 | 4.5905 | +166.14% | 2.8413 | 0.000 |
| `beam` | scipy_cobyqa | 8/10 | 2.9724 | +72.33% | 2.0694 | 0.124 |
| `g08` | optuna_tpe | 10/10 | -0.0888 | +7.29% | -0.0955 | 0.069 |
| `g08` | **libga_clshade** | 10/10 | -0.0864 | +9.82% | -0.0944 | 0.000 |
| `g08` | scipy_cobyqa | 10/10 | -0.0291 | +69.59% | -0.0958 | 0.084 |
| `g08` | **libga_cbo** | 10/10 | -0.0284 | +70.32% | -0.0955 | 0.053 |
| `g08` | random | 9/10 | -0.0083 | +91.39% | -0.0747 | 0.000 |

## Track 5 — Multi-objective optimization

200 evaluations on 8-variable problems (expensive regime) and 10,000 evaluations on the standard sizes (cheap regime). IGD+ is measured against the analytical Pareto front, on all evaluated points.

| Problem | Evaluations | Solver | Median IGD+ (↓) | IQR | Median HV (↑) | Wall (s) |
|---|---:|---|---:|---:|---:|---:|
| `DTLZ2-8D-3obj` | 200 | **libga_sa_moead** | 0.0830 | [0.0802 ; 0.0976] | 0.5643 | 0.024 |
| `DTLZ2-8D-3obj` | 200 | pymoo_nsga2 | 0.1827 | [0.1665 ; 0.2000] | 0.3424 | 0.010 |
| `DTLZ2-8D-3obj` | 200 | pymoo_moead | 0.1910 | [0.1775 ; 0.2160] | 0.3752 | 0.032 |
| `DTLZ2-8D-3obj` | 200 | **libga_moead** | 0.2044 | [0.1888 ; 0.2193] | 0.2701 | 0.005 |
| `ZDT1-8D` | 200 | **libga_sa_moead** | 0.4287 | [0.3154 ; 0.4520] | 0.3700 | 0.015 |
| `ZDT1-8D` | 200 | **libga_moead** | 0.8707 | [0.6879 ; 0.9624] | 0.0025 | 0.002 |
| `ZDT1-8D` | 200 | pymoo_nsga2 | 0.9356 | [0.8724 ; 1.0069] | 0.0000 | 0.007 |
| `ZDT1-8D` | 200 | pymoo_moead | 0.9621 | [0.7130 ; 1.2003] | 0.0000 | 0.026 |
| `ZDT2-8D` | 200 | **libga_sa_moead** | 0.3350 | [0.3350 ; 0.3350] | 0.1100 | 0.014 |
| `ZDT2-8D` | 200 | pymoo_moead | 1.4289 | [1.3173 ; 1.5983] | 0.0000 | 0.026 |
| `ZDT2-8D` | 200 | pymoo_nsga2 | 1.6101 | [1.3699 ; 2.1118] | 0.0000 | 0.007 |
| `ZDT2-8D` | 200 | **libga_moead** | 1.6174 | [1.2283 ; 1.7410] | 0.0000 | 0.002 |
| `ZDT3-8D` | 200 | **libga_sa_moead** | 0.5605 | [0.2051 ; 0.7029] | 0.5699 | 0.015 |
| `ZDT3-8D` | 200 | pymoo_nsga2 | 0.6726 | [0.5663 ; 0.8996] | 0.2886 | 0.007 |
| `ZDT3-8D` | 200 | **libga_moead** | 0.7336 | [0.5722 ; 0.8690] | 0.2154 | 0.002 |
| `ZDT3-8D` | 200 | pymoo_moead | 1.0207 | [0.8104 ; 1.2252] | 0.0833 | 0.026 |
| `DTLZ2-12D-3obj` | 10,000 | **libga_moead** | 0.0101 | [0.0096 ; 0.0105] | 0.7802 | 0.265 |
| `DTLZ2-12D-3obj` | 10,000 | pymoo_moead | 0.0124 | [0.0112 ; 0.0133] | 0.7770 | 1.701 |
| `DTLZ2-12D-3obj` | 10,000 | pymoo_nsga2 | 0.0131 | [0.0127 ; 0.0136] | 0.7771 | 0.390 |
| `ZDT1-30D` | 10,000 | **libga_moead** | 0.0035 | [0.0034 ; 0.0039] | 0.8701 | 0.098 |
| `ZDT1-30D` | 10,000 | pymoo_nsga2 | 0.0158 | [0.0148 ; 0.0175] | 0.8496 | 0.235 |
| `ZDT1-30D` | 10,000 | pymoo_moead | 0.0358 | [0.0278 ; 0.0403] | 0.8134 | 1.407 |
| `ZDT2-30D` | 10,000 | **libga_moead** | 0.0033 | [0.0032 ; 0.0070] | 0.5360 | 0.104 |
| `ZDT2-30D` | 10,000 | pymoo_nsga2 | 0.0300 | [0.0247 ; 0.0325] | 0.4878 | 0.244 |
| `ZDT2-30D` | 10,000 | pymoo_moead | 0.2204 | [0.1251 ; 0.2824] | 0.2398 | 1.405 |
| `ZDT3-30D` | 10,000 | **libga_moead** | 0.0024 | [0.0021 ; 0.0030] | 1.3238 | 0.123 |
| `ZDT3-30D` | 10,000 | pymoo_nsga2 | 0.0125 | [0.0098 ; 0.0144] | 1.2902 | 0.259 |
| `ZDT3-30D` | 10,000 | pymoo_moead | 0.0236 | [0.0155 ; 0.0285] | 1.2621 | 1.438 |
