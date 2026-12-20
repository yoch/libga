# Libga Hard Quality-First Benchmark Suite (V8.2 / V8.3)

Quality-oriented, adversarial benchmark suite designed to evaluate Libga solvers on difficult continuous, constrained, noisy, and structured combinatorial problems where **solution quality** matters at least as much as solver speed — especially in realistic expensive black-box regimes where objective evaluation cost dominates solver overhead.

## Tracks

- **Track 1A — Expensive Black-Box Continuous (100–250 evals, 9 seeds)**:
  - `ODE-DuffingVdP-8D` (8D nonlinear coupled ODE parameter identification via RK4)
  - `CEC-RotHybrid-12D` (12D rotated hybrid multi-modal composition)
  - `RotRosenbrock-20D` (20D rotated Rosenbrock valley)
  - `NoisyHartmann6` (6D Hartmann with $\sigma = 0.05$ additive Gaussian noise, evaluated on true noiseless objective)
  - `NoisyHartmann6-HighNoise` (6D Hartmann with $\sigma = 0.10$ additive Gaussian noise, evaluated on true noiseless objective)
- **Track 1B — Non-Separable 30D Medium-Budget (5,000 evals, 7 seeds)**:
  - `RotEllipsoid-30D` ($\kappa = 10^6$), `RotRosenbrock-30D`
- **Track 2 — Tightly Constrained and Multi-Objective Black-Box (120–160 evals, 9 seeds)**:
  - `WeldedBeam-4D` (nonlinear inequality constraints, 120 evals), `NarrowCorridor-8D` (3 coupled nonlinear inequalities, feasible volume < 1.5%, 150 evals)
  - `RotZDT3-10D` (rotated, disconnected non-convex two-objective front, 160 evals; hypervolume)
- **Track 3 — Hard Structured Combinatorial (0.40s wall-clock, 7 seeds)**:
  - `Hard-PW-MaxSAT-500` (frustrated partial weighted MaxSAT, 500 vars)
  - `Hard-QAP-Grid60` (60-facility Manhattan grid QAP), `Hard-QAP-AsymReal50` (asymmetric real-world-like QAP)
  - `Hard-TSP-Clustered1000` (20 tight clusters, 1,000 cities), `Hard-TSP-MultiScale2200` (28 multi-scale clusters + sparse background, 2,200 cities)

## Build & Run

```bash
c++ -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread \
    benchmarks/v8_2_hard_quality/hard_bench.cpp -o /tmp/hard_bench
/tmp/hard_bench /tmp/hard_results.jsonl
python3 benchmarks/v8_2_hard_quality/analyze_hard_benchmarks.py \
    /tmp/hard_results.jsonl /tmp/REPORT-HARD-QUALITY.md
```

The analyzer (standard library only) reports, per problem and solver: median, IQR, best, median anytime score at 50% of the budget, feasibility rate (Track 2), hypervolume (RotZDT3), gap to a proven Held-Karp lower bound or to the best observed result (Track 3), and, for Track 1A, the share of wall-clock time spent in the solver itself if one evaluation cost 10 ms or 100 ms.

Tracks 1A, 1B and 2 use fixed evaluation budgets and are deterministic for a given compiler and platform. Track 3 runs at equal wall-clock time (0.40 s), so its numbers depend on the machine; compare solvers within one run, not across machines. `REPORT-HARD-QUALITY.md` and `hard_results.jsonl` in this directory are the reference run on Apple Silicon (see the report header).
