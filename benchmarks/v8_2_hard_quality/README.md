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
- **Track 2 — Tightly Constrained Black-Box (120–160 evals, 9 seeds)**:
  - `WeldedBeam-4D` (7 nonlinear inequality constraints), `PressureVessel-4D`, `G06-ThinFeasible-2D` (~0.0066% feasible volume)
- **Track 3 — Hard Structured Combinatorial (0.40s wall-clock, 7 seeds)**:
  - `Hard-PW-MaxSAT-500` (frustrated partial weighted MaxSAT, 500 vars)
  - `Hard-QAP-Grid60` (60-facility Manhattan grid QAP), `Hard-QAP-AsymReal50` (asymmetric real-world-like QAP)
  - `Hard-TSP-Clustered1000` (20 tight clusters, 1,000 cities), `Hard-TSP-MultiScale2200` (28 multi-scale clusters + sparse background, 2,200 cities)

## Build & Run

```bash
g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread \
    benchmarks/v8_2_hard_quality/hard_bench.cpp -o /tmp/hard_bench
/tmp/hard_bench /tmp/hard_results.jsonl
python3 benchmarks/v8_2_hard_quality/analyze_hard_benchmarks.py \
    /tmp/hard_results.jsonl /tmp/REPORT-HARD-QUALITY.md
```

The analyzer computes median/mean/IQR, Wilcoxon signed-rank p-values, Cliff's $\delta$ effect sizes, normalized anytime AUC, and realistic expensive-oracle wall-clock break-even tables ($T_{\text{eval}} \in \{0\text{ ms}, 10\text{ ms}, 100\text{ ms}, 1\text{ s}\}$).
