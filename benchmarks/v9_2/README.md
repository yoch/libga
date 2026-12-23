# Noisy observations in BatchBayesOpt

`BatchBayesOptConfig::noisy_observations` gives the batch and asynchronous optimizer the noisy mode that `BayesOpt` has had since V8.3. It is off by default.

- **Use it** when repeated evaluations of one point give different scores (simulation, timing, experiments).
- **Leave it off** for deterministic objectives: it is clearly worse there (noise 0 in the table).
- **When evaluations can run one at a time, prefer the noisy `BayesOpt`.** At equal evaluations it is usually as good or better. The batch mode is worth it when parallel evaluations save time.
- **Set `max_archive` to at least the number of evaluations you plan** (the default is 112).
- With Ask/Tell, call `refresh_incumbent()` after the last `tell()`.

## Results

Fixed evaluations, 500 paired seeds, additive Gaussian noise. Median regret of the reported point on the noise-free function (lower is better). W/L counts the seeds won and lost against the default batch mode. The asynchronous runs keep `q` proposals in flight and complete them in random order.

| Problem | Evals | Noise | q | Diversity | Batch default | Batch noisy (W/L) | Batch noisy async (W/L) | Sequential noisy (W/L) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Hartmann-6 | 100 | 0 | 4 | prior | 0.052 | 0.105 (124/376) | 0.123 (132/368) | 0.021 (367/133) |
| Hartmann-6 | 100 | 0.1 | 4 | prior | 0.237 | 0.170 (324/176) | 0.192 (290/210) | 0.100 (402/98) |
| Hartmann-6 | 100 | 0.3 | 4 | prior | 0.604 | 0.352 (358/142) | 0.401 (351/149) | 0.331 (368/132) |
| Hartmann-6 | 100 | 0.3 | 4 | schur | 0.577 | 0.349 (362/138) | 0.301 (383/117) | 0.331 (365/135) |
| Hartmann-6 | 100 | 0.3 | 8 | prior | 0.599 | 0.549 (285/215) | 0.598 (246/254) | 0.331 (382/118) |
| Hartmann-6 | 100 | 0.6 | 4 | prior | 1.176 | 0.652 (343/157) | 0.719 (333/167) | 0.631 (351/149) |
| Quadratic-8 | 120 | 0 | 4 | prior | 0.131 | 0.356 (78/422) | 0.360 (70/430) | 0.123 (258/242) |
| Quadratic-8 | 120 | 0.5 | 4 | prior | 1.408 | 0.782 (360/140) | 0.801 (361/139) | 0.734 (382/118) |
| Quadratic-8 | 120 | 2 | 4 | prior | 3.534 | 2.087 (392/108) | 2.056 (379/121) | 2.313 (368/132) |
| Quadratic-8 | 120 | 2 | 8 | schur | 3.566 | 2.517 (382/118) | 2.306 (391/109) | 2.313 (384/116) |
| Ackley-10 | 150 | 0 | 4 | prior | 3.287 | 3.514 (194/306) | 3.599 (186/314) | 2.644 (390/110) |
| Ackley-10 | 150 | 1 | 4 | prior | 9.950 | 5.137 (478/22) | 5.092 (472/28) | 5.239 (456/44) |
| Ackley-10 | 150 | 1 | 8 | prior | 9.477 | 5.714 (457/43) | 5.840 (463/37) | 5.239 (453/47) |

- With noise and `q = 4`, the option wins 58–96% of the seeds in every row.
- The gain shrinks with larger batches on Hartmann-6: at `q = 8`, 285 wins to 215, and none in the asynchronous mode (246 to 254).

### Beyond 112 evaluations

The model holds at most `max_archive` observations: the quarter with the lowest raw scores, and the most recent others. In noisy mode this drops useful evidence. Median regret, 500 paired seeds, `q = 4`, default diversity mode. W/L counts the seeds won and lost by the full archive against the default one.

| Problem | Evals | Noise | Batch default | Batch noisy, max_archive 112 | Batch noisy, max_archive = evals (W/L) |
|---|---:|---:|---:|---:|---:|
| Hartmann-6 | 300 | 0.3 | 0.418 | 0.206 | 0.166 (328/171) |
| Quadratic-8 | 300 | 2 | 2.850 | 1.612 | 0.983 (389/111) |
| Ackley-10 | 300 | 1 | 8.364 | 4.325 | 4.038 (304/196) |
| Hartmann-6 | 500 | 0.3 | 0.360 | 0.179 | 0.112 (362/138) |
| Quadratic-8 | 500 | 2 | 2.586 | 1.421 | 0.704 (415/85) |
| Ackley-10 | 500 | 1 | 6.843 | 3.950 | 3.592 (352/148) |

- Even with the default archive, the noisy mode stays well ahead of the default batch mode.
- The full archive costs more computation: about 0.2 s instead of 0.04 s for a whole 500-evaluation run in 6 dimensions (Apple M5 Pro, 12 runs at a time). That is negligible when evaluations are expensive.

Limits: three synthetic functions and noise of constant variance. Heavy-tailed or point-dependent noise was not tested.

Reproduce (about 15 CPU-minutes; the medians above come from Apple Silicon, AppleClang):

```bash
c++ -std=c++17 -O3 -Iinclude -pthread benchmarks/v9_2/noisy_batch.cpp -o noisy_batch
./noisy_batch 500
```

## Design choices

Each was checked by an ablation on the same 13 cases, run by `run()`. Every choice matches the noisy `BayesOpt`.

| Choice | Alternative | Outcome |
|---|---|---|
| Expected improvement measured from the best posterior mean | From the lowest warped observation | Alternative has the worse median in all 13 cases (500 seeds; 90 wins to 410 on Hartmann-6 at noise 0.1) |
| Nugget 0.15 | 0.05 | No clear winner on noisy cases: ahead on most Hartmann-6 cases, behind on Ackley-10 (300 seeds) |
| Nugget 0.15 | 0.40 | Alternative worse in 11 of 13 cases, about even in the two `schur` cases (300 seeds) |
| Trust-region progress when an observation of the batch beats the incumbent's score | When the incumbent moves to a new point | Mixed, no clear winner (300 seeds) |

Raising the nugget alone, without the posterior-mean incumbent and threshold, gave irregular results: worse than the default on Hartmann-6 at noise 0.1 (73 wins to 127, 200 seeds).
