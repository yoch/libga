#!/usr/bin/env python3
"""Realistic comparison of libga against specialised solvers.

Tracks (see README.md):
  tsp   TSPLIB 442-13,509 cities vs LKH-3 (elkai), equal wall-clock time.
  cvrp  CVRPLIB X 147-1,000 customers vs PyVRP (ILS), equal wall-clock time.
  bbo   Expensive black-box (fixed evaluations) vs BoTorch, Optuna, pycma, Nevergrad,
        including a real hyperparameter-tuning objective (~0.1-0.3 s per evaluation).
  cons  Constrained engineering design (fixed evaluations) vs SciPy COBYQA and Optuna TPE.
  mo    Multi-objective (fixed evaluations) vs pymoo NSGA-II / MOEA/D.

Every library runs with its default settings. Every returned solution is re-evaluated
independently in this script. Results are appended to a JSONL file, one line per run;
runs already present in the file are skipped, so an interrupted campaign can resume.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import gzip
import hashlib
import json
import math
import platform
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import libga

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path.home() / "data" / "datasets" / "libga" / "realistic"


class BudgetExhausted(Exception):
    pass


# ----------------------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------------------

class Sink:
    def __init__(self, path: Path):
        self.path = path
        self.done = {}
        self.header = None
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r["track"] == "provenance":
                        self.header = r
                    elif self.key(r) in self.done:
                        raise ValueError(f"duplicate run {self.key(r)}")
                    else:
                        self.done[self.key(r)] = r

    @staticmethod
    def key(r: Dict[str, Any]) -> Tuple:
        return (r["track"], r["problem"], r.get("budget"), r["solver"], r["seed"])

    def has(self, track, problem, budget, solver, seed) -> bool:
        return (track, problem, budget, solver, seed) in self.done

    def write(self, r: Dict[str, Any]) -> None:
        if r["track"] == "provenance" and self.path.exists() and self.path.stat().st_size:
            if not self.header or any(self.header.get(k) != v for k, v in r.items() if k != "time"):
                raise ValueError("different provenance, start a new results file")
            return
        if self.key(r) in self.done:
            raise ValueError(f"duplicate run {self.key(r)}")
        with self.path.open("a") as f:
            f.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
        self.done[self.key(r)] = r
        extra = {k: r[k] for k in ("score", "gap_pct", "hv", "feasible", "wall_s") if k in r}
        print(f"[{r['track']}] {r['problem']} b={r.get('budget')} {r['solver']} s={r['seed']} {extra}", flush=True)


# ----------------------------------------------------------------------------------------
# Track: TSP vs LKH-3
# ----------------------------------------------------------------------------------------

TSP_OPT = {  # TSPLIB optimal tour lengths (TSP-BEST.html)
    "pcb442": 50778, "rat783": 8806, "pr1002": 259045, "pcb1173": 56892, "d1291": 50801,
    "fl1577": 22249, "pr2392": 378032, "rl5915": 565530, "usa13509": 19982859,
}
TSP_BUDGETS = {"pcb442": (0.5, 2.0), "rat783": (0.5, 2.0), "pr1002": (2.0, 10.0), "pcb1173": (2.0, 10.0),
               "d1291": (2.0, 10.0), "fl1577": (2.0, 10.0), "pr2392": (5.0, 20.0),
               "rl5915": (30.0, 120.0), "usa13509": (120.0,)}
# LKH-3 needs its candidate-set preprocessing (subgradient ascent) before the first tour: measured
# 2.3 s on pr2392, 15 s on rl5915 and 90 s on usa13509. The budgets above leave it time for that.
TSP_MAX_SEEDS = {"rl5915": 3, "usa13509": 3}


def read_tsplib(path: Path) -> np.ndarray:
    text = gzip.open(path, "rt").read()
    lines = text.splitlines()
    if not any("EDGE_WEIGHT_TYPE" in l and "EUC_2D" in l for l in lines[:12]):
        raise ValueError(path)
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("NODE_COORD_SECTION")) + 1
    pts = []
    for l in lines[start:]:
        s = l.strip()
        if not s or s == "EOF":
            break
        parts = s.split()
        pts.append((float(parts[1]), float(parts[2])))
    return np.array(pts, dtype=np.float64)


def tour_length_euc2d(pts: np.ndarray, tour: Sequence[int]) -> int:
    t = np.asarray(tour, dtype=np.int64)
    if sorted(t.tolist()) != list(range(len(pts))):
        raise ValueError("tour is not a permutation")
    d = pts[t] - pts[np.roll(t, -1)]
    return int(np.floor(np.sqrt((d * d).sum(axis=1)) + 0.5).sum())


def solve_lkh(params, problem):
    from elkai import _elkai
    t0 = time.perf_counter()
    tour = _elkai.solve_problem(params, problem)
    return tour, time.perf_counter() - t0


def run_tsp(sink: Sink, data: Path, seeds: Sequence[int], instances: Sequence[str]) -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    for name in instances:
        pts = read_tsplib(data / "tsplib" / f"{name}.tsp.gz")
        n = len(pts)
        problem = (f"TYPE : TSP\nDIMENSION : {n}\nEDGE_WEIGHT_TYPE : EUC_2D\nNODE_COORD_SECTION\n"
                   + "".join(f"{k + 1} {float(x)} {float(y)}\n" for k, (x, y) in enumerate(pts)) + "EOF\n")
        for budget in TSP_BUDGETS[name]:
            for seed in seeds:
                if seed > TSP_MAX_SEEDS.get(name, seed):
                    continue
                if sink.has("tsp", name, budget, "libga_tsp", seed):
                    continue
                # LKH-3 first: libga then gets exactly the wall time LKH actually used.
                prior = sink.done.get(("tsp", name, budget, "lkh3", seed))
                if prior:
                    lkh_wall = prior["wall_s"]
                else:
                    params = (f"RUNS = 1\nMAX_TRIALS = 1000000000\nSEED = {seed}\n"
                              f"TOTAL_TIME_LIMIT = {budget}\nTRACE_LEVEL = 0\nPROBLEM_FILE = :stdin:\n")
                    # LKH has process-global state. Exclude interpreter startup and IPC from both budgets.
                    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
                        tour, lkh_wall = pool.submit(solve_lkh, params, problem).result()
                    if tour:
                        lkh_len = tour_length_euc2d(pts, [v - 1 for v in tour])
                        sink.write(dict(track="tsp", problem=name, n=n, budget=budget, solver="lkh3", seed=seed,
                                        score=lkh_len, gap_pct=100.0 * (lkh_len - TSP_OPT[name]) / TSP_OPT[name],
                                        wall_s=lkh_wall))
                    else:  # time limit reached before the first tour
                        sink.write(dict(track="tsp", problem=name, n=n, budget=budget, solver="lkh3", seed=seed,
                                        score=None, gap_pct=None, wall_s=lkh_wall, no_tour=True))
                t0 = time.perf_counter()
                s = libga.TspSolver(pts, integer_distances=True, seed=seed)
                build = time.perf_counter() - t0
                s.run(libga.Budget.from_seconds(max(0.0, lkh_wall - build)))
                wall = time.perf_counter() - t0
                length = tour_length_euc2d(pts, [int(v) for v in s.best])
                if abs(length - float(s.best_score)) > 0.5:
                    raise RuntimeError(f"libga TSP score mismatch {length} vs {s.best_score}")
                sink.write(dict(track="tsp", problem=name, n=n, budget=budget, solver="libga_tsp", seed=seed,
                                score=length, gap_pct=100.0 * (length - TSP_OPT[name]) / TSP_OPT[name],
                                wall_s=wall, target_wall_s=lkh_wall))


# ----------------------------------------------------------------------------------------
# Track: CVRP vs PyVRP (ILS) or HGS-CVRP
# ----------------------------------------------------------------------------------------

CVRP_BKS = {
    "X-n148-k46": 43448, "X-n195-k51": 44225, "X-n242-k48": 82751, "X-n289-k60": 95151,
    "X-n336-k84": 139111, "X-n420-k130": 107798, "X-n524-k153": 154593, "X-n655-k131": 106780,
    "X-n819-k171": 158118, "X-n1001-k43": 72332,
}
CVRP_BUDGETS = (5.0, 30.0)


def read_cvrplib(path: Path) -> Tuple[np.ndarray, np.ndarray, int]:
    text = path.read_text()
    cap = int(re.search(r"CAPACITY\s*:\s*(\d+)", text).group(1))
    dim = int(re.search(r"DIMENSION\s*:\s*(\d+)", text).group(1))
    if not re.search(r"EDGE_WEIGHT_TYPE\s*:\s*EUC_2D", text):
        raise ValueError(path)
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip().startswith("NODE_COORD_SECTION")) + 1
    coords = np.array([[float(v) for v in lines[i + k].split()[1:3]] for k in range(dim)])
    j = next(k for k, l in enumerate(lines) if l.strip().startswith("DEMAND_SECTION")) + 1
    dem = np.array([int(lines[j + k].split()[1]) for k in range(dim)], dtype=np.int64)
    d = next(k for k, l in enumerate(lines) if l.strip().startswith("DEPOT_SECTION")) + 1
    if int(lines[d].split()[0]) != 1:
        raise ValueError("depot must be node 1")
    return coords, dem, cap


def cvrp_cost(coords: np.ndarray, dem: np.ndarray, cap: int, routes: Sequence[Sequence[int]]) -> int:
    """routes: lists of node indices in 1..n-1 (0 = depot)."""
    seen = sorted(v for r in routes for v in r)
    if seen != list(range(1, len(coords))):
        raise ValueError("routes do not visit every customer exactly once")
    total = 0
    for r in routes:
        if not r:
            continue
        if int(dem[list(r)].sum()) > cap:
            raise ValueError("capacity violated")
        path = [0, *r, 0]
        for a, b in zip(path, path[1:]):
            total += int(math.floor(math.hypot(*(coords[a] - coords[b])) + 0.5))
    return total


def run_cvrp(sink: Sink, data: Path, seeds: Sequence[int], instances: Sequence[str], track="cvrp") -> None:
    hgs = track == "hgs"
    if hgs:
        import hygese
    else:
        from pyvrp import read, solve
        from pyvrp.stop import MaxRuntime
    solver = "hgs_cvrp" if hgs else "pyvrp_ils"
    for name in instances:
        path = data / "cvrplib" / f"{name}.vrp"
        coords, dem, cap = read_cvrplib(path)
        if hgs:
            pdata = dict(x_coordinates=coords[:, 0].copy(), y_coordinates=coords[:, 1].copy(),
                         demands=dem, vehicle_capacity=cap)
        else:
            pdata = read(path, round_func="round")
        custs = np.column_stack([coords[1:], dem[1:].astype(np.float64)])
        bks = CVRP_BKS[name]
        for budget in CVRP_BUDGETS:
            for seed in seeds:
                if sink.has(track, name, budget, "libga_cvrp", seed):
                    continue
                prior = sink.done.get((track, name, budget, solver, seed))
                if prior:
                    pv_wall = prior["wall_s"]
                else:
                    t0 = time.perf_counter()
                    if hgs:
                        params = hygese.AlgorithmParameters(seed=seed, timeLimit=budget)
                        res = hygese.Solver(params, verbose=False).solve_cvrp(pdata, rounding=True)
                        pv_wall = time.perf_counter() - t0
                        routes, reported = res.routes, res.cost
                    else:
                        res = solve(pdata, stop=MaxRuntime(budget), seed=seed, display=False, collect_stats=False)
                        pv_wall = time.perf_counter() - t0
                        if not res.best.is_feasible():
                            raise RuntimeError("infeasible PyVRP result")
                        routes = [[a.idx + 1 for a in r if a.is_client()] for r in res.best.routes()]
                        reported = res.best.distance()
                    pv_cost = cvrp_cost(coords, dem, cap, routes)
                    if pv_cost != reported:
                        raise RuntimeError(f"{solver} solution check failed {pv_cost} vs {reported}")
                    sink.write(dict(track=track, problem=name, n=len(coords) - 1, budget=budget, solver=solver,
                                    seed=seed, score=pv_cost, gap_pct=100.0 * (pv_cost - bks) / bks,
                                    wall_s=pv_wall, routes=len(routes)))
                t0 = time.perf_counter()
                s = libga.CvrpSolver(float(coords[0, 0]), float(coords[0, 1]), custs, cap,
                                     integer_distances=True, seed=seed)
                build = time.perf_counter() - t0
                s.run(libga.Budget.from_seconds(max(0.0, pv_wall - build)))
                wall = time.perf_counter() - t0
                sol = s.decoded_solution()
                lroutes = [[int(v) for v in r] for r in sol["routes"]]  # 1-based, 0 = depot
                cost = cvrp_cost(coords, dem, cap, lroutes)
                if abs(cost - float(sol["cost"])) > 0.5:
                    raise RuntimeError(f"libga CVRP score mismatch {cost} vs {sol['cost']}")
                sink.write(dict(track=track, problem=name, n=len(coords) - 1, budget=budget, solver="libga_cvrp",
                                seed=seed, score=cost, gap_pct=100.0 * (cost - bks) / bks, wall_s=wall,
                                target_wall_s=pv_wall, routes=len(lroutes)))


# ----------------------------------------------------------------------------------------
# Continuous problems
# ----------------------------------------------------------------------------------------

class Problem:
    def __init__(self, name, lo, hi, fn, budget, true_fn=None, seeds=None, optimum=None):
        self.name, self.fn, self.budget = name, fn, budget
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.true_fn = true_fn or fn
        self.seeds = seeds
        self.optimum = optimum

    @property
    def dim(self) -> int:
        return len(self.lo)


def _ode_simulate(p: Sequence[float], steps=200, dt=0.04):
    p0, p1, p2, p3, p4, p5, p6, p7 = (float(v) for v in p)

    def rhs(t, x1, v1, x2, v2):
        return (v1,
                -p0 * x1 - p2 * x1 ** 3 + p4 * (1.0 - x1 * x1) * v1 + p6 * (x2 - x1) + 0.5 * math.cos(1.1 * t),
                v2,
                -p1 * x2 - p3 * x2 ** 3 - p5 * v2 + p7 * (x1 - x2))

    s = [1.2, 0.0, -0.7, 0.4]
    y1, y2 = [], []
    for step in range(steps):
        t = step * dt
        k1 = rhs(t, *s)
        k2 = rhs(t + 0.5 * dt, *[s[i] + 0.5 * dt * k1[i] for i in range(4)])
        k3 = rhs(t + 0.5 * dt, *[s[i] + 0.5 * dt * k2[i] for i in range(4)])
        k4 = rhs(t + dt, *[s[i] + dt * k3[i] for i in range(4)])
        s = [s[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(4)]
        if not all(math.isfinite(v) and abs(v) < 1e4 for v in s):
            y1 += [1e4] * (steps - step)
            y2 += [1e4] * (steps - step)
            return y1, y2
        y1.append(s[0])
        y2.append(s[2])
    return y1, y2


_ODE_TRUE = (1.35, 0.85, 0.72, 1.15, 0.42, 0.68, 0.55, 0.38)
_ODE_REF = _ode_simulate(_ODE_TRUE)


def ode8(x) -> float:
    y1, y2 = _ode_simulate(x)
    r1, r2 = _ODE_REF
    return sum((a - b) ** 2 + (c - d) ** 2 for a, b, c, d in zip(y1, r1, y2, r2)) / len(r1)


_H6_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
                  [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]], dtype=float)
_H6_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]], dtype=float)
_H6_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def hartmann6(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(-(_H6_ALPHA * np.exp(-(_H6_A * (x - _H6_P) ** 2).sum(axis=1))).sum())


class NoisyHartmann6:
    """Gaussian noise (sigma = 0.1), drawn from a per-run generator seeded with the run seed."""

    def __init__(self, seed: int, sigma: float = 0.1):
        self.rng = np.random.default_rng(10_000 + seed)
        self.sigma = sigma

    def __call__(self, x) -> float:
        return hartmann6(x) + self.sigma * float(self.rng.standard_normal())


_ROT10 = np.linalg.qr(np.random.default_rng(20261220).standard_normal((10, 10)))[0]


def rot_rosenbrock10(x) -> float:
    z = _ROT10 @ (np.asarray(x, dtype=float) - 1.0) + 1.0
    return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (1.0 - z[:-1]) ** 2))


_HGB_DATA = None
SKLEARN_HOME = DEFAULT_DATA / "sklearn"


def hgb_cv_rmse(x) -> float:
    """3-fold CV RMSE of HistGradientBoostingRegressor on California Housing (20,640 rows; real cost)."""
    global _HGB_DATA
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import KFold, cross_val_score
    if _HGB_DATA is None:
        from sklearn.datasets import fetch_california_housing
        _HGB_DATA = fetch_california_housing(return_X_y=True, data_home=str(SKLEARN_HOME))
    X, y = _HGB_DATA
    lr, leaves, min_leaf, l2, max_feat, max_depth = (float(v) for v in x)
    model = HistGradientBoostingRegressor(
        learning_rate=10.0 ** lr, max_leaf_nodes=int(round(2 ** leaves)), min_samples_leaf=int(round(min_leaf)),
        l2_regularization=10.0 ** l2, max_features=max_feat, max_depth=int(round(max_depth)),
        max_iter=100, early_stopping=False, random_state=0)
    s = cross_val_score(model, X, y, cv=KFold(3, shuffle=True, random_state=0),
                        scoring="neg_root_mean_squared_error")
    return float(-s.mean())


def bbo_problems(seed: int) -> List[Problem]:
    return [
        Problem("ODE-DuffingVdP-8D", [0.1, 0.1, 0, 0, 0.05, 0.05, 0, 0], [3, 3, 2.5, 2.5, 2, 2, 2, 2], ode8, 120,
                optimum=0.0),
        Problem("NoisyHartmann6", [0] * 6, [1] * 6, NoisyHartmann6(seed), 100, true_fn=hartmann6,
                optimum=-3.32237),
        Problem("RotRosenbrock-10D", [-5] * 10, [10] * 10, rot_rosenbrock10, 150, optimum=0.0),
        Problem("HGB-Tuning-6D", [-3, 1, 1, -6, 0.1, 2], [0, 7, 100, 1, 1, 12], hgb_cv_rmse, 100,
                seeds=range(1, 6)),
    ]


# ----------------------------------------------------------------------------------------
# Track: expensive black-box (fixed evaluations)
# ----------------------------------------------------------------------------------------

class Counted:
    """Records every evaluation (time spent in the objective, point, value) and enforces the budget."""

    def __init__(self, prob: Problem):
        self.prob = prob
        self.xs: List[np.ndarray] = []
        self.ys: List[float] = []
        self.obj_time = 0.0

    def __call__(self, x) -> float:
        if len(self.ys) >= self.prob.budget:
            raise BudgetExhausted()
        x = np.clip(np.asarray(x, dtype=np.float64).copy(), self.prob.lo, self.prob.hi)
        t = time.perf_counter()
        y = float(self.prob.fn(x))
        self.obj_time += time.perf_counter() - t
        self.xs.append(x)
        self.ys.append(y)
        return y

    def unit(self, u) -> float:
        u = np.asarray(u, dtype=np.float64)
        return self(self.prob.lo + u * (self.prob.hi - self.prob.lo))


def solve_bbo(solver: str, prob: Problem, seed: int, ev: Counted) -> None:
    d, B = prob.dim, prob.budget
    lo, hi = prob.lo, prob.hi
    if solver == "libga_bo":
        libga.BayesOpt(ev, lo, hi, seed=seed).run(libga.Budget(B))
    elif solver == "libga_sa_sepcma":
        libga.SurrogateSepCmaEs(ev, lo, hi, seed=seed).run(libga.Budget(B))
    elif solver == "libga_sa_lshade":
        libga.SurrogateLShade(ev, lo, hi, seed=seed).run(libga.Budget(B))
    elif solver == "random":
        rng = np.random.default_rng(seed)
        for _ in range(B):
            ev.unit(rng.random(d))
    elif solver == "pycma":
        import cma
        rng = np.random.default_rng(seed)
        es = cma.CMAEvolutionStrategy(rng.random(d), 0.25, {"bounds": [0, 1], "seed": seed, "verbose": -9,
                                                             "maxfevals": B})
        while True:
            xs = es.ask()
            fs = []
            for x in xs:
                fs.append(ev.unit(x))
            es.tell(xs, fs)
    elif solver == "nevergrad":
        import nevergrad as ng
        param = ng.p.Array(shape=(d,), lower=0.0, upper=1.0)
        param.random_state = np.random.RandomState(seed)
        opt = ng.optimizers.NGOpt(parametrization=param, budget=B)
        for _ in range(B):
            cand = opt.ask()
            opt.tell(cand, ev.unit(cand.value))
    elif solver in ("optuna_gp", "optuna_tpe"):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        sampler = (optuna.samplers.GPSampler(seed=seed) if solver == "optuna_gp"
                   else optuna.samplers.TPESampler(seed=seed, multivariate=True))
        study = optuna.create_study(sampler=sampler)
        study.optimize(lambda t: ev.unit([t.suggest_float(f"x{i}", 0.0, 1.0) for i in range(d)]), n_trials=B)
    elif solver == "botorch_logei":
        solve_botorch(prob, seed, ev)
    else:
        raise ValueError(solver)


def solve_botorch(prob: Problem, seed: int, ev: Counted) -> None:
    """Standard BoTorch loop: Sobol initial design (2d points), SingleTaskGP, LogEI, optimize_acqf."""
    import torch
    from botorch.acquisition import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from torch.quasirandom import SobolEngine
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    d, B = prob.dim, prob.budget
    n_init = min(B, 2 * d)
    X = SobolEngine(d, scramble=True, seed=seed).draw(n_init).to(torch.double)
    Y = torch.tensor([[-ev.unit(x.numpy())] for x in X], dtype=torch.double)
    bounds = torch.stack([torch.zeros(d), torch.ones(d)]).to(torch.double)
    while len(ev.ys) < B:
        model = SingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            acq = LogExpectedImprovement(model, best_f=Y.max())
            cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=10, raw_samples=512)
        y = -ev.unit(cand[0].numpy())
        X = torch.cat([X, cand])
        Y = torch.cat([Y, torch.tensor([[y]], dtype=torch.double)])


BBO_SOLVERS = ("libga_bo", "libga_sa_sepcma", "libga_sa_lshade", "botorch_logei", "optuna_gp", "optuna_tpe",
               "pycma", "nevergrad", "random")


def run_bbo(sink: Sink, seeds: Sequence[int], problems: Optional[Sequence[str]], solvers: Sequence[str]) -> None:
    for pi, pname in enumerate(p.name for p in bbo_problems(0)):
        if problems and pname not in problems:
            continue
        for seed in seeds:
            for solver in solvers:
                prob = bbo_problems(seed)[pi]
                if prob.seeds is not None and seed not in prob.seeds:
                    continue
                if sink.has("bbo", pname, prob.budget, solver, seed):
                    continue
                ev = Counted(prob)
                t0 = time.perf_counter()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        solve_bbo(solver, prob, seed, ev)
                except BudgetExhausted:
                    pass
                wall = time.perf_counter() - t0
                if len(ev.ys) != prob.budget:
                    raise RuntimeError(f"{solver} used {len(ev.ys)} evaluations instead of {prob.budget}")
                # Recommendation rule, identical for every solver: the best observed point.
                k = int(np.argmin(ev.ys))
                score = float(prob.true_fn(ev.xs[k]))
                best_so_far = np.minimum.accumulate(np.asarray(ev.ys))
                anytime = {f"{q}": float(prob.true_fn(ev.xs[int(np.argmin(ev.ys[: max(1, prob.budget * q // 100)]))]))
                           for q in (25, 50)}
                sink.write(dict(track="bbo", problem=pname, budget=prob.budget, solver=solver, seed=seed,
                                score=score, observed_best=float(best_so_far[-1]), anytime=anytime,
                                wall_s=wall, objective_s=ev.obj_time, overhead_s=wall - ev.obj_time))


# ----------------------------------------------------------------------------------------
# Track: constrained engineering design (fixed evaluations)
# ----------------------------------------------------------------------------------------

def eval_spring(x):
    d, D, N = (float(v) for v in x)
    g0 = 1.0 - (D ** 3 * N) / (71785.0 * d ** 4)
    g1 = (1e6 + (d - D)) if D <= d + 1e-9 else (
        (4.0 * D * D - d * D) / (12566.0 * (D * d ** 3 - d ** 4)) + 1.0 / (5108.0 * d * d) - 1.0)
    g2 = 1.0 - (140.45 * d) / (D * D * N)
    g3 = (d + D) / 1.5 - 1.0
    return (N + 2.0) * D * d * d, [g0, g1, g2, g3]


def eval_vessel(x):
    ts, th, R, L = (float(v) for v in x)
    g = [-ts + 0.0193 * R, -th + 0.00954 * R,
         -math.pi * R * R * L - (4.0 / 3.0) * math.pi * R ** 3 + 1296000.0, L - 240.0]
    return 0.6224 * ts * R * L + 1.7781 * th * R * R + 3.1661 * ts * ts * L + 19.84 * ts * ts * R, g


def eval_beam(x):
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    h, l, t, b = (float(v) for v in x)
    sq2 = math.sqrt(2.0)
    tau1 = P / (sq2 * h * l)
    M = P * (L + 0.5 * l)
    ht = 0.5 * (h + t)
    R = math.sqrt(0.25 * l * l + ht * ht)
    J = 2.0 * (sq2 * h * l * ((l * l) / 12.0 + ht * ht))
    tau2 = (M * R) / J
    tau = math.sqrt(tau1 * tau1 + 2.0 * tau1 * tau2 * (l / (2.0 * R)) + tau2 * tau2)
    sigma = (6.0 * P * L) / (b * t * t)
    delta = (4.0 * P * L ** 3) / (E * t ** 3 * b)
    Pc = (4.013 * E * math.sqrt((t * t * b ** 6) / 36.0) / (L * L)) * (1.0 - (t / (2.0 * L)) * math.sqrt(E / (4.0 * G)))
    g = [tau - 13600.0, sigma - 30000.0, h - b, 0.10471 * h * h + 0.04811 * t * b * (14.0 + l) - 5.0,
         0.125 - h, delta - 0.25, P - Pc]
    return 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l), g


def eval_g08(x):
    x0, x1 = (float(v) for v in x)
    s0 = math.sin(2.0 * math.pi * x0)
    return (-(s0 ** 3 * math.sin(2.0 * math.pi * x1)) / (x0 ** 3 * (x0 + x1)),
            [x0 * x0 - x1 + 1.0, 1.0 - x0 + (x1 - 4.0) ** 2])


CONS = {  # name: (lo, hi, fn, best known feasible value)
    "spring": ([0.05, 0.25, 2.0], [2.0, 1.3, 15.0], eval_spring, 0.0126652),
    "vessel": ([0.0625, 0.0625, 10.0, 10.0], [6.1875, 6.1875, 200.0, 200.0], eval_vessel, 5885.33),
    "beam": ([0.1, 0.1, 0.1, 0.1], [2.0, 10.0, 10.0, 2.0], eval_beam, 1.724852),
    "g08": ([0.001, 0.001], [10.0, 10.0], eval_g08, -0.0958250),
}
CONS_BUDGET = 150
CONS_SOLVERS = ("libga_cbo", "libga_clshade", "scipy_cobyqa", "optuna_tpe", "random")


def run_cons(sink: Sink, seeds: Sequence[int], solvers: Sequence[str]) -> None:
    if "scipy_cobyqa" in solvers:
        from scipy.optimize import Bounds, NonlinearConstraint, minimize
    for name, (lo, hi, fn, best_known) in CONS.items():
        lo_a, hi_a = np.array(lo, float), np.array(hi, float)
        d = len(lo)
        for seed in seeds:
            for solver in solvers:
                if sink.has("cons", name, CONS_BUDGET, solver, seed):
                    continue
                cache: Dict[Tuple[float, ...], Tuple[float, List[float]]] = {}
                order: List[Tuple[float, ...]] = []

                calls = 0

                def joint(x):
                    nonlocal calls
                    calls += 1
                    key = tuple(float(v) for v in np.clip(np.asarray(x, float), lo_a, hi_a))
                    if key not in cache:
                        if len(order) >= CONS_BUDGET:
                            raise BudgetExhausted()
                        cache[key] = fn(key)
                        order.append(key)
                    return cache[key]

                t0 = time.perf_counter()
                try:
                    if solver in ("libga_cbo", "libga_clshade"):
                        cls = libga.ConstrainedBayesOpt if solver == "libga_cbo" else libga.ConstrainedLShade
                        opt = cls(joint, lo_a, hi_a, num_constraints=len(fn(lo)[1]), seed=seed)
                        while len(order) < CONS_BUDGET and calls < 10 * CONS_BUDGET:
                            opt.run(libga.Budget(CONS_BUDGET - len(order)))
                    elif solver == "scipy_cobyqa":
                        # Restarted from a new random point until the budget is used up.
                        rng = np.random.default_rng(seed)
                        while len(order) < CONS_BUDGET:
                            x0 = lo_a + rng.random(d) * (hi_a - lo_a)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                minimize(lambda x: joint(x)[0], x0, method="COBYQA", bounds=Bounds(lo_a, hi_a),
                                         constraints=[NonlinearConstraint(lambda x: np.array(joint(x)[1]),
                                                                          -np.inf, 0.0)],
                                         options={"maxfev": CONS_BUDGET - len(order)})
                    elif solver == "optuna_tpe":
                        import optuna
                        optuna.logging.set_verbosity(optuna.logging.ERROR)
                        study = optuna.create_study(sampler=optuna.samplers.TPESampler(
                            seed=seed, multivariate=True,
                            constraints_func=lambda t: t.user_attrs["g"]))

                        def obj(t):
                            o, g = joint([t.suggest_float(f"x{i}", lo[i], hi[i]) for i in range(d)])
                            t.set_user_attr("g", list(g))
                            return o
                        study.optimize(obj, n_trials=CONS_BUDGET)
                    elif solver == "random":
                        rng = np.random.default_rng(seed)
                        for _ in range(CONS_BUDGET):
                            joint(lo_a + rng.random(d) * (hi_a - lo_a))
                except BudgetExhausted:
                    pass
                wall = time.perf_counter() - t0
                if len(order) != CONS_BUDGET:
                    raise RuntimeError(f"{solver}: {len(order)} distinct evaluations in {calls} calls")
                feas = [cache[k][0] for k in order if max(cache[k][1]) <= 0.0]
                best = min(feas) if feas else None
                sink.write(dict(track="cons", problem=name, budget=CONS_BUDGET, solver=solver, seed=seed,
                                evaluations=len(order), calls=calls, feasible=best is not None, score=best,
                                gap_pct=None if best is None else 100.0 * (best - best_known) / abs(best_known),
                                wall_s=wall))


# ----------------------------------------------------------------------------------------
# Track: multi-objective (fixed evaluations)
# ----------------------------------------------------------------------------------------

def mo_problems(level: str, holdout=False):
    """Low budget (expensive objectives): 8 variables. High budget (cheap objectives): standard sizes."""
    from pymoo.problems import get_problem
    if holdout:
        return {
            "WFG4-8D": (get_problem("wfg4", n_var=8, n_obj=2, k=4), [2.2, 4.4]),
            "WFG9-8D": (get_problem("wfg9", n_var=8, n_obj=2, k=4), [2.2, 4.4]),
            "DTLZ1-8D-3obj": (get_problem("dtlz1", n_var=8, n_obj=3), [0.55] * 3),
            "DTLZ3-8D-3obj": (get_problem("dtlz3", n_var=8, n_obj=3), [1.1] * 3),
        }
    n_zdt, n_dtlz = (8, 8) if level == "low" else (30, 12)
    return {
        f"ZDT1-{n_zdt}D": (get_problem("zdt1", n_var=n_zdt), [1.1, 1.1]),
        f"ZDT2-{n_zdt}D": (get_problem("zdt2", n_var=n_zdt), [1.1, 1.1]),
        f"ZDT3-{n_zdt}D": (get_problem("zdt3", n_var=n_zdt), [1.1, 1.1]),
        f"DTLZ2-{n_dtlz}D-3obj": (get_problem("dtlz2", n_var=n_dtlz, n_obj=3), [1.1, 1.1, 1.1]),
    }


MO_BUDGETS = {"low": 200, "high": 10000}
MO_POP = {"low": 20, "high": 100}
MO_SOLVERS = {"low": ("libga_sa_moead", "libga_moead", "pymoo_nsga2", "pymoo_moead"),
              "high": ("libga_moead", "pymoo_nsga2", "pymoo_moead")}


def run_mo(sink: Sink, seeds: Sequence[int], holdout=False) -> None:
    from pymoo.indicators.hv import HV
    from pymoo.indicators.igd_plus import IGDPlus
    from pymoo.optimize import minimize as pmin
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.util.nds.non_dominated_sorting import find_non_dominated
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.util.ref_dirs import get_reference_directions

    for level, B in MO_BUDGETS.items():
        if holdout and level != "low":
            continue
        for pname, (pp, ref) in mo_problems(level, holdout).items():
            lo, hi = np.asarray(pp.xl, float), np.asarray(pp.xu, float)
            m = pp.n_obj
            if pname.startswith("WFG"):
                # Two-objective concave WFG4/9 front, scaled by (2,4). No random front sampling.
                theta = np.linspace(0.0, np.pi / 2, 501)
                pf = np.column_stack((2 * np.sin(theta), 4 * np.cos(theta)))
            elif m == 2:
                pf = pp.pareto_front()
            else:
                pf = pp.pareto_front(get_reference_directions("das-dennis", 3, n_partitions=30))
            for seed in seeds:
                for solver in MO_SOLVERS[level]:
                    if sink.has("mo", pname, B, solver, seed):
                        continue
                    F: List[np.ndarray] = []

                    def f(x):
                        if len(F) >= B:
                            raise BudgetExhausted()
                        out = pp.evaluate(np.clip(np.asarray(x, float), lo, hi)[None, :])
                        out = np.asarray(out, float).reshape(-1)[:m]
                        F.append(out)
                        return out.tolist()

                    class Wrapped(ElementwiseProblem):
                        def __init__(self):
                            super().__init__(n_var=len(lo), n_obj=m, xl=lo, xu=hi)

                        def _evaluate(self, x, out, *a, **k):
                            out["F"] = f(x)

                    t0 = time.perf_counter()
                    try:
                        if solver in ("libga_sa_moead", "libga_sa_sbx", "libga_sa_compact"):
                            cfg = libga.SurrogateMoeadConfig()
                            if solver == "libga_sa_sbx":
                                cfg.variation = libga.MoeadVariation.sbx
                            elif solver == "libga_sa_compact":
                                cfg = libga.SurrogateMoeadConfig.compact_sbx()
                            libga.SurrogateMoeaD(f, lo, hi, num_objectives=m, seed=seed, config=cfg).run(libga.Budget(B))
                        elif solver == "libga_moead":
                            libga.MoeaD(f, lo, hi, num_objectives=m, seed=seed).run(libga.Budget(B))
                        else:
                            pop = MO_POP[level]
                            if solver == "pymoo_nsga2":
                                alg = NSGA2(pop_size=pop)
                            else:
                                parts = pop - 1 if m == 2 else (5 if level == "low" else 13)
                                alg = MOEAD(get_reference_directions("das-dennis", m, n_partitions=parts),
                                            n_neighbors=max(5, pop // 10))
                            pmin(Wrapped(), alg, ("n_eval", B), seed=seed, verbose=False)
                    except BudgetExhausted:
                        pass
                    wall = time.perf_counter() - t0
                    if len(F) != B:
                        raise RuntimeError(f"{solver}: {len(F)} evaluations, expected {B}")
                    A = np.unique(F, axis=0)
                    nd = A[find_non_dominated(A)]
                    sink.write(dict(track="mo", problem=pname, budget=B, solver=solver, seed=seed,
                                    evaluations=len(F), hv=float(HV(ref_point=np.array(ref))(nd)),
                                    igd_plus=float(IGDPlus(pf)(nd)), front_size=int(len(nd)), wall_s=wall))


# ----------------------------------------------------------------------------------------

def provenance() -> Dict[str, Any]:
    import importlib.metadata as md
    pk = {}
    for p in ("libga", "numpy", "scipy", "elkai", "pyvrp", "hygese", "botorch", "gpytorch", "torch", "optuna", "cma",
              "nevergrad", "pymoo", "scikit-learn", "greenlet"):
        try:
            pk[p] = md.version(p)
        except md.PackageNotFoundError:
            pk[p] = None
    return dict(track="provenance", problem="-", solver="-", seed=0, budget=None, python=sys.version.split()[0],
                platform=platform.platform(), machine=platform.machine(), packages=pk,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                libga_build=getattr(libga, "__build_info__", None), time=time.strftime("%Y-%m-%dT%H:%M:%S"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", choices=("tsp", "cvrp", "hgs", "bbo", "cons", "mo", "holdout"), action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--seeds", type=int, default=None, help="number of seeds (default depends on the track)")
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--solvers", nargs="*", default=None)
    a = ap.parse_args()
    global SKLEARN_HOME
    SKLEARN_HOME = a.data / "sklearn"
    sink = Sink(a.out)
    sink.write(provenance())
    for track in a.track:
        if track == "tsp":
            run_tsp(sink, a.data, range(1, (a.seeds or 5) + 1), a.instances or list(TSP_OPT))
        elif track in ("cvrp", "hgs"):
            run_cvrp(sink, a.data, range(1, (a.seeds or 3) + 1), a.instances or list(CVRP_BKS), track)
        elif track == "bbo":
            run_bbo(sink, range(1, (a.seeds or 10) + 1), a.instances, a.solvers or BBO_SOLVERS)
        elif track == "cons":
            run_cons(sink, range(1, (a.seeds or 10) + 1), a.solvers or CONS_SOLVERS)
        elif track in ("mo", "holdout"):
            run_mo(sink, range(1, (a.seeds or 10) + 1), track == "holdout")


if __name__ == "__main__":
    main()
