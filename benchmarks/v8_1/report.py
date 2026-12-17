#!/usr/bin/env python3
"""Libga V8.1 Python Bindings Benchmark & Independent Integrity Verifier.

Modes:
  --run        Execute all 6 V8.1 suites comparing libga Python bindings against
               SciPy, Optuna (GPSampler/TPESampler/CmaEsSampler/NSGAIISampler),
               and OR-Tools Routing (native C++ RegisterTransitMatrix TSP & VRPTW),
               plus C++ vs Python parity, equal-work GIL release speedup, and
               event-traced async Python ThreadPoolExecutor throughput.
               Writes benchmarks/v8_1/results.json and docs/REPORT-V8-1.md.
  --check      Pure-stdlib independent verification of results.json (safe under `python3 -O`;
               requires NO external packages such as numpy/scipy/optuna/ortools/libga).
  --check-md   Additionally verifies docs/REPORT-V8-1.md is byte-identical to the
               Markdown rendered from results.json.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "v8_1_v2"

EXPECTED_ROUTING_DATASETS = (
    "benchmarks/data/kroA100.txt",
    "benchmarks/data/ch150.txt",
    "benchmarks/data/pr226.txt",
    "benchmarks/data/a280.txt",
    "benchmarks/data/final-uniform-300.txt",
    "benchmarks/data/vrptw-solomon50.txt",
    "benchmarks/data/vrptw-solomon100.txt",
)

TSP_INSTANCES = (
    ("kroA100", "benchmarks/data/kroA100.txt", True),
    ("ch150", "benchmarks/data/ch150.txt", True),
    ("pr226", "benchmarks/data/pr226.txt", True),
    ("a280", "benchmarks/data/a280.txt", True),
    ("final-uniform-300", "benchmarks/data/final-uniform-300.txt", False),
)
TSP_BUDGETS_S = (0.15, 0.50)
TSP_LIBGA_SEEDS = (8501, 8502, 8503, 8504, 8505)
TSP_ORTOOLS_REPS = (0, 1, 2, 3, 4)

VRPTW_INSTANCES = (
    ("vrptw-solomon50", "benchmarks/data/vrptw-solomon50.txt"),
    ("vrptw-solomon100", "benchmarks/data/vrptw-solomon100.txt"),
)
VRPTW_BUDGETS_S = (0.25, 0.50)
VRPTW_LIBGA_SEEDS = (8511, 8512, 8513, 8514, 8515)
VRPTW_ORTOOLS_REPS = (0, 1, 2, 3, 4)

# ============================================================================
# Pure-stdlib helpers & canonical mathematical oracles (shared by --run & --check)
# ============================================================================

def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def is_strict_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_headers_digest(repo: Path) -> str:
    h = hashlib.sha256()
    inc = repo / "include"
    files = sorted(p for p in inc.rglob("*.hpp") if p.is_file())
    require(len(files) > 0, f"no headers found under {inc}")
    for p in files:
        rel = p.relative_to(repo).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_python_bindings_digest(repo: Path) -> str:
    h = hashlib.sha256()
    files: List[Path] = []
    pp = repo / "pyproject.toml"
    require(pp.is_file(), f"missing {pp}")
    files.append(pp)
    py_dir = repo / "python"
    patterns = [
        "CMakeLists.txt",
        "src/*.hpp",
        "src/*.cpp",
        "libga/*.py",
        "libga/py.typed",
    ]
    for pat in patterns:
        files.extend(sorted(py_dir.glob(pat)))
    files = sorted({p for p in files if p.is_file()})
    require(len(files) >= 6, f"incomplete python binding sources under {py_dir}")
    for p in files:
        rel = p.relative_to(repo).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def async_job_is_slow(seed: int, job_idx: int) -> int:
    """Deterministic per-seed 25% Bernoulli slow latency indicator (SplitMix64 hash)."""
    x = ((seed * 0x9E3779B97F4A7C15) ^ (job_idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
    return 1 if (x & 3) == 0 else 0


# --- Continuous benchmarks ---

_HARTMANN6_ALPHA = (1.0, 1.2, 3.0, 3.2)
_HARTMANN6_A = (
    (10.0, 3.0, 17.0, 3.5, 1.7, 8.0),
    (0.05, 10.0, 17.0, 0.1, 8.0, 14.0),
    (3.0, 3.5, 1.7, 10.0, 17.0, 8.0),
    (17.0, 8.0, 0.05, 10.0, 0.1, 14.0),
)
_HARTMANN6_P = (
    (0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886),
    (0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991),
    (0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650),
    (0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381),
)


def eval_hartmann6(x: Sequence[float]) -> float:
    total = 0.0
    for i in range(4):
        s = 0.0
        ai = _HARTMANN6_A[i]
        pi = _HARTMANN6_P[i]
        for j in range(6):
            d = float(x[j]) - pi[j]
            s += ai[j] * d * d
        total -= _HARTMANN6_ALPHA[i] * math.exp(-s)
    return total


def eval_ackley10(x: Sequence[float]) -> float:
    n = 10
    s1 = 0.0
    s2 = 0.0
    two_pi = 2.0 * math.pi
    for j in range(n):
        v = float(x[j])
        s1 += v * v
        s2 += math.cos(two_pi * v)
    return -20.0 * math.exp(-0.2 * math.sqrt(s1 / n)) - math.exp(s2 / n) + 20.0 + math.e


def eval_rosenbrock10(x: Sequence[float]) -> float:
    s = 0.0
    for j in range(9):
        a = float(x[j])
        b = float(x[j + 1])
        d1 = b - a * a
        d2 = 1.0 - a
        s += 100.0 * d1 * d1 + d2 * d2
    return s


def eval_rastrigin10(x: Sequence[float]) -> float:
    n = 10
    two_pi = 2.0 * math.pi
    s = 10.0 * n
    for j in range(n):
        v = float(x[j])
        s += v * v - 10.0 * math.cos(two_pi * v)
    return s


CONT_SPECS: Dict[str, Tuple[int, List[float], List[float], Callable[[Sequence[float]], float]]] = {
    "hartmann6": (6, [0.0] * 6, [1.0] * 6, eval_hartmann6),
    "ackley10": (10, [-5.0] * 10, [5.0] * 10, eval_ackley10),
    "rosenbrock10": (10, [-2.0] * 10, [2.0] * 10, eval_rosenbrock10),
    "rastrigin10": (10, [-5.12] * 10, [5.12] * 10, eval_rastrigin10),
}


# --- Constrained engineering benchmarks (exact V7/V8 formulas, g_k(x) <= 0 feasible) ---

def eval_spring(x: Sequence[float]) -> Tuple[float, List[float]]:
    d, D, N = float(x[0]), float(x[1]), float(x[2])
    d2 = d * d
    d3 = d2 * d
    d4 = d2 * d2
    D2 = D * D
    D3 = D2 * D
    g0 = 1.0 - (D3 * N) / (71785.0 * d4)
    if D <= d + 1e-9:
        g1 = 1e6 + (d - D)
    else:
        g1 = (4.0 * D2 - d * D) / (12566.0 * (D * d3 - d4)) + 1.0 / (5108.0 * d2) - 1.0
    g2 = 1.0 - (140.45 * d) / (D2 * N)
    g3 = (d + D) / 1.5 - 1.0
    obj = (N + 2.0) * D * d2
    return obj, [g0, g1, g2, g3]


def eval_vessel(x: Sequence[float]) -> Tuple[float, List[float]]:
    ts, th, R, L = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    g0 = -ts + 0.0193 * R
    g1 = -th + 0.00954 * R
    g2 = -math.pi * R * R * L - (4.0 / 3.0) * math.pi * R * R * R + 1296000.0
    g3 = L - 240.0
    obj = 0.6224 * ts * R * L + 1.7781 * th * R * R + 3.1661 * ts * ts * L + 19.84 * ts * ts * R
    return obj, [g0, g1, g2, g3]


def eval_beam(x: Sequence[float]) -> Tuple[float, List[float]]:
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    tau_max, sigma_max, delta_max = 13600.0, 30000.0, 0.25
    h, l, t, b = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    sq2 = math.sqrt(2.0)
    tau1 = P / (sq2 * h * l)
    M = P * (L + 0.5 * l)
    ht = 0.5 * (h + t)
    R = math.sqrt(0.25 * l * l + ht * ht)
    J = 2.0 * (sq2 * h * l * ((l * l) / 12.0 + ht * ht))
    tau2 = (M * R) / J
    tau = math.sqrt(tau1 * tau1 + 2.0 * tau1 * tau2 * (l / (2.0 * R)) + tau2 * tau2)
    sigma = (6.0 * P * L) / (b * t * t)
    delta = (4.0 * P * L * L * L) / (E * t * t * t * b)
    Pc = (4.013 * E * math.sqrt((t * t * b * b * b * b * b * b) / 36.0) / (L * L)) * (
        1.0 - (t / (2.0 * L)) * math.sqrt(E / (4.0 * G))
    )
    g = [
        tau - tau_max,
        sigma - sigma_max,
        h - b,
        0.10471 * h * h + 0.04811 * t * b * (14.0 + l) - 5.0,
        0.125 - h,
        delta - delta_max,
        P - Pc,
    ]
    obj = 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l)
    return obj, g


def eval_g08(x: Sequence[float]) -> Tuple[float, List[float]]:
    x0, x1 = float(x[0]), float(x[1])
    g0 = x0 * x0 - x1 + 1.0
    g1 = 1.0 - x0 + (x1 - 4.0) * (x1 - 4.0)
    s0 = math.sin(2.0 * math.pi * x0)
    obj = -(s0 * s0 * s0 * math.sin(2.0 * math.pi * x1)) / (x0 * x0 * x0 * (x0 + x1))
    return obj, [g0, g1]


CONS_SPECS: Dict[str, Tuple[int, int, List[float], List[float], Callable[[Sequence[float]], Tuple[float, List[float]]]]] = {
    "spring": (3, 4, [0.05, 0.25, 2.0], [2.0, 1.3, 15.0], eval_spring),
    "vessel": (4, 4, [0.0625, 0.0625, 10.0, 10.0], [6.1875, 6.1875, 200.0, 200.0], eval_vessel),
    "beam": (4, 7, [0.1, 0.1, 0.1, 0.1], [2.0, 10.0, 10.0, 2.0], eval_beam),
    "g08": (2, 2, [0.001, 0.001], [10.0, 10.0], eval_g08),
}


# --- Multi-objective benchmarks & exact 2D Hypervolume ---

def eval_zdt1_6d(x: Sequence[float]) -> List[float]:
    f1 = float(x[0])
    s = sum(float(x[i]) for i in range(1, 6))
    g = 1.0 + 9.0 * s / 5.0
    f2 = g * (1.0 - math.sqrt(max(0.0, f1 / g)))
    return [f1, f2]


def eval_dtlz2_6d(x: Sequence[float]) -> List[float]:
    g = sum((float(x[i]) - 0.5) ** 2 for i in range(1, 6))
    ang = 0.5 * math.pi * float(x[0])
    return [(1.0 + g) * math.cos(ang), (1.0 + g) * math.sin(ang)]


MO_SPECS: Dict[str, Tuple[int, int, List[float], List[float], Tuple[float, float], Callable[[Sequence[float]], List[float]]]] = {
    "zdt1_6d": (6, 2, [0.0] * 6, [1.0] * 6, (1.1, 1.1), eval_zdt1_6d),
    "dtlz2_6d": (6, 2, [0.0] * 6, [1.0] * 6, (2.5, 2.5), eval_dtlz2_6d),
}


def nondominated_2d_indices(pts: Sequence[Sequence[float]]) -> List[int]:
    nd: List[int] = []
    seen_f = set()
    n = len(pts)
    for i in range(n):
        fi0, fi1 = float(pts[i][0]), float(pts[i][1])
        dom = False
        for j in range(n):
            if i == j:
                continue
            fj0, fj1 = float(pts[j][0]), float(pts[j][1])
            if fj0 <= fi0 and fj1 <= fi1 and (fj0 < fi0 or fj1 < fi1):
                dom = True
                break
        if not dom:
            fk = (fi0, fi1)
            if fk not in seen_f:
                seen_f.add(fk)
                nd.append(i)
    return nd


def hypervolume_2d(pts: Sequence[Sequence[float]], ref: Tuple[float, float]) -> float:
    r0, r1 = ref
    valid = [(float(p[0]), float(p[1])) for p in pts if p[0] < r0 and p[1] < r1]
    if not valid:
        return 0.0
    valid.sort(key=lambda t: (t[0], t[1]))
    hv = 0.0
    cur_y = r1
    for x0, y0 in valid:
        if y0 < cur_y:
            hv += (r0 - x0) * (cur_y - y0)
            cur_y = y0
    return hv


# --- Routing dataset parsers & pure-Python evaluators ---

def load_tsp_file(path: Path) -> List[Tuple[float, float]]:
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    n = int(lines[0])
    pts: List[Tuple[float, float]] = []
    for ln in lines[1 : 1 + n]:
        a, b = ln.split()
        pts.append((float(a), float(b)))
    require(len(pts) == n, f"TSP file {path} expected {n} points, got {len(pts)}")
    return pts


def tsp_edge_dist(a: Tuple[float, float], b: Tuple[float, float], integer_distances: bool) -> float:
    d = math.hypot(a[0] - b[0], a[1] - b[1])
    return float(math.floor(d + 0.5)) if integer_distances else d


def verify_tsp_tour(pts: Sequence[Tuple[float, float]], tour: Sequence[int], integer_distances: bool) -> float:
    n = len(pts)
    require(isinstance(tour, list) and len(tour) == n, f"TSP tour len {len(tour) if isinstance(tour, list) else -1} != {n}")
    seen = [False] * n
    for c in tour:
        require(is_strict_int(c) and 0 <= c < n and not seen[c], f"invalid TSP city {c}")
        seen[c] = True
    tot = 0.0
    for i in range(n):
        tot += tsp_edge_dist(pts[tour[i]], pts[tour[(i + 1) % n]], integer_distances)
    return tot


def load_vrptw_file(path: Path) -> Tuple[int, List[float], List[List[float]]]:
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    n_cust, cap = map(int, lines[0].split())
    dep_parts = [float(v) for v in lines[1].split()]
    depot = [dep_parts[0], dep_parts[1], 0.0, dep_parts[2], dep_parts[3], dep_parts[4]]
    custs: List[List[float]] = []
    for ln in lines[2 : 2 + n_cust]:
        p = [float(v) for v in ln.split()]
        custs.append([p[0], p[1], p[2], p[3], p[4], p[5]])
    require(len(custs) == n_cust, f"VRPTW file {path} expected {n_cust} customers, got {len(custs)}")
    return cap, depot, custs


def verify_vrptw_routes(
    cap: int, depot: Sequence[float], custs: Sequence[Sequence[float]], routes: Sequence[Sequence[int]]
) -> Tuple[float, float, bool]:
    n = len(custs)
    seen = [False] * (n + 1)
    nodes = [depot] + list(custs)
    tot_dist = 0.0
    tot_tw = 0.0
    require(isinstance(routes, list) and len(routes) >= 1, "VRPTW routes must be a non-empty list")
    for r in routes:
        require(isinstance(r, list) and len(r) > 0, "empty VRPTW route")
        load = 0
        t = float(depot[3])
        prev = 0
        for u in r:
            require(is_strict_int(u) and 1 <= u <= n and not seen[u], f"invalid VRPTW customer {u}")
            seen[u] = True
            load += int(round(nodes[u][2]))
            d = math.hypot(nodes[prev][0] - nodes[u][0], nodes[prev][1] - nodes[u][1])
            tot_dist += d
            arr = t + d
            if arr < nodes[u][3]:
                arr = float(nodes[u][3])
            if arr > nodes[u][4]:
                tot_tw += arr - float(nodes[u][4])
                arr = float(nodes[u][4])
            t = arr + float(nodes[u][5])
            prev = u
        require(load <= cap, f"VRPTW route load {load} exceeds capacity {cap}")
        d_ret = math.hypot(nodes[prev][0] - nodes[0][0], nodes[prev][1] - nodes[0][1])
        tot_dist += d_ret
        if t + d_ret > nodes[0][4]:
            tot_tw += (t + d_ret) - float(nodes[0][4])
    require(all(seen[1:]), "VRPTW routes did not visit every customer")
    return tot_dist, tot_tw, (tot_tw <= 1e-6)


# ============================================================================
# Suite Execution (--run mode, lazy imports of libga/numpy/scipy/optuna/ortools)
# ============================================================================

class _EvalBudgetStop(Exception):
    pass


def _run_all_suites(repo: Path) -> Dict[str, Any]:
    import concurrent.futures
    import threading
    import numpy as np
    import scipy
    import scipy.optimize
    import optuna
    import ortools
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    import torch
    import libga
    import libga._libga as _ext

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        nb_ver = importlib.metadata.version("nanobind")
    except importlib.metadata.PackageNotFoundError:
        nb_ver = "build-time"
    ext_path = Path(_ext.__file__).resolve()
    ext_sha256 = sha256_file(ext_path)

    def _check_box(x: Sequence[float], lo: Sequence[float], hi: Sequence[float]) -> List[float]:
        out = [float(v) for v in x]
        for v, a, b in zip(out, lo, hi):
            require(math.isfinite(v) and a - 1e-12 <= v <= b + 1e-12, f"x out of bounds: {v} not in [{a}, {b}]")
        return out

    # ------------------------------------------------------------------------
    # Suite 1: Expensive Continuous (100 evals, 10 seeds)
    # ------------------------------------------------------------------------
    print("[V8.1] Suite 1: Expensive Continuous (100 evals, 10 seeds)...", flush=True)
    s1_seeds = list(range(8101, 8111))
    s1_budget = 100
    s1_problems = ["hartmann6", "ackley10", "rosenbrock10"]
    s1_solvers = ["libga_bo", "libga_sa_sepcma", "libga_sa_lshade", "optuna_gp", "optuna_tpe", "scipy_de"]
    suite1_rows: List[Dict[str, Any]] = []

    for pname in s1_problems:
        dim, lo, hi, fn = CONT_SPECS[pname]
        lo_arr = np.array(lo, dtype=np.float64)
        hi_arr = np.array(hi, dtype=np.float64)
        bounds_list = list(zip(lo, hi))
        for seed in s1_seeds:
            for solver_name in s1_solvers:
                calls = 0
                best_y = float("inf")
                best_x: Optional[List[float]] = None

                def counted_fn(x_in: Any) -> float:
                    nonlocal calls, best_y, best_x
                    if calls >= s1_budget:
                        raise _EvalBudgetStop()
                    xv = [float(v) for v in x_in]
                    y = fn(xv)
                    calls += 1
                    if y < best_y:
                        best_y = y
                        best_x = xv
                    return y

                t0 = time.perf_counter()
                if solver_name == "libga_bo":
                    opt = libga.BayesOpt(counted_fn, lo_arr, hi_arr, seed=seed)
                    opt.run(libga.Budget(s1_budget))
                    require(opt.evaluations == s1_budget and calls == s1_budget, "libga_bo eval mismatch")
                    best_x = opt.best.tolist()
                    best_y = float(opt.best_score)
                elif solver_name == "libga_sa_sepcma":
                    opt = libga.SurrogateSepCmaEs(counted_fn, lo_arr, hi_arr, seed=seed)
                    opt.run(libga.Budget(s1_budget))
                    require(opt.evaluations == s1_budget and calls == s1_budget, "libga_sa_sepcma eval mismatch")
                    best_x = opt.best.tolist()
                    best_y = float(opt.best_score)
                elif solver_name == "libga_sa_lshade":
                    opt = libga.SurrogateLShade(counted_fn, lo_arr, hi_arr, seed=seed)
                    opt.run(libga.Budget(s1_budget))
                    require(opt.evaluations == s1_budget and calls == s1_budget, "libga_sa_lshade eval mismatch")
                    best_x = opt.best.tolist()
                    best_y = float(opt.best_score)
                elif solver_name == "optuna_gp":
                    sampler = optuna.samplers.GPSampler(seed=seed)
                    st = optuna.create_study(direction="minimize", sampler=sampler)
                    def _obj_gp(trial: Any) -> float:
                        xv = [trial.suggest_float(f"x{i}", lo[i], hi[i]) for i in range(dim)]
                        return counted_fn(xv)
                    st.optimize(_obj_gp, n_trials=s1_budget)
                elif solver_name == "optuna_tpe":
                    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
                    st = optuna.create_study(direction="minimize", sampler=sampler)
                    def _obj_tpe(trial: Any) -> float:
                        xv = [trial.suggest_float(f"x{i}", lo[i], hi[i]) for i in range(dim)]
                        return counted_fn(xv)
                    st.optimize(_obj_tpe, n_trials=s1_budget)
                elif solver_name == "scipy_de":
                    try:
                        scipy.optimize.differential_evolution(
                            counted_fn, bounds_list, seed=seed, maxiter=500, popsize=3, polish=False
                        )
                    except _EvalBudgetStop:
                        pass
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                require(best_x is not None and calls == s1_budget, f"suite1 {pname}/{solver_name}/s{seed} calls={calls}")
                suite1_rows.append({
                    "problem": pname,
                    "solver": solver_name,
                    "seed": seed,
                    "budget": s1_budget,
                    "wrapper_evals": calls,
                    "best_score": float(best_y),
                    "best_x": _check_box(best_x, lo, hi),
                    "elapsed_ms": round(elapsed_ms, 3),
                })

    # ------------------------------------------------------------------------
    # Suite 2: Derivative-Free Continuous (2,000 evals, 10 seeds)
    # ------------------------------------------------------------------------
    print("[V8.1] Suite 2: Derivative-Free Continuous (2,000 evals, 10 seeds)...", flush=True)
    s2_seeds = list(range(8201, 8211))
    s2_budget = 2000
    s2_problems = ["ackley10", "rosenbrock10", "rastrigin10"]
    s2_solvers = ["libga_lshade", "libga_sepcma", "scipy_de", "scipy_da", "optuna_cmaes"]
    suite2_rows: List[Dict[str, Any]] = []

    for pname in s2_problems:
        dim, lo, hi, fn = CONT_SPECS[pname]
        lo_arr = np.array(lo, dtype=np.float64)
        hi_arr = np.array(hi, dtype=np.float64)
        bounds_list = list(zip(lo, hi))
        for seed in s2_seeds:
            for solver_name in s2_solvers:
                calls = 0
                best_y = float("inf")
                best_x = None

                def counted_fn2(x_in: Any) -> float:
                    nonlocal calls, best_y, best_x
                    if calls >= s2_budget:
                        raise _EvalBudgetStop()
                    xv = [float(v) for v in x_in]
                    y = fn(xv)
                    calls += 1
                    if y < best_y:
                        best_y = y
                        best_x = xv
                    return y

                t0 = time.perf_counter()
                if solver_name == "libga_lshade":
                    opt = libga.LShade(counted_fn2, lo_arr, hi_arr, seed=seed)
                    opt.run(libga.Budget(s2_budget))
                    require(opt.evaluations == s2_budget and calls == s2_budget, "libga_lshade eval mismatch")
                    best_x = opt.best.tolist()
                    best_y = float(opt.best_score)
                elif solver_name == "libga_sepcma":
                    opt = libga.SepCmaEs(counted_fn2, lo_arr, hi_arr, seed=seed)
                    opt.run(libga.Budget(s2_budget))
                    require(opt.evaluations == s2_budget and calls == s2_budget, "libga_sepcma eval mismatch")
                    best_x = opt.best.tolist()
                    best_y = float(opt.best_score)
                elif solver_name == "scipy_de":
                    try:
                        scipy.optimize.differential_evolution(
                            counted_fn2, bounds_list, seed=seed, maxiter=500, popsize=5, polish=False
                        )
                    except _EvalBudgetStop:
                        pass
                elif solver_name == "scipy_da":
                    try:
                        scipy.optimize.dual_annealing(
                            counted_fn2, bounds_list, seed=seed, maxfun=s2_budget, maxiter=1000
                        )
                    except _EvalBudgetStop:
                        pass
                elif solver_name == "optuna_cmaes":
                    sampler = optuna.samplers.CmaEsSampler(seed=seed)
                    st = optuna.create_study(direction="minimize", sampler=sampler)
                    def _obj_cma(trial: Any) -> float:
                        xv = [trial.suggest_float(f"x{i}", lo[i], hi[i]) for i in range(dim)]
                        return counted_fn2(xv)
                    st.optimize(_obj_cma, n_trials=s2_budget)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                require(best_x is not None and 1 <= calls <= s2_budget, f"suite2 {pname}/{solver_name}/s{seed} calls={calls}")
                suite2_rows.append({
                    "problem": pname,
                    "solver": solver_name,
                    "seed": seed,
                    "budget": s2_budget,
                    "wrapper_evals": calls,
                    "best_score": float(best_y),
                    "best_x": _check_box(best_x, lo, hi),
                    "elapsed_ms": round(elapsed_ms, 3),
                })

    # ------------------------------------------------------------------------
    # Suite 3: Constrained Engineering (150 evals, 10 seeds)
    # Reports BOTH unique_evals (cached joint queries) AND physical_calls transparently.
    # ------------------------------------------------------------------------
    print("[V8.1] Suite 3: Constrained Engineering (150 evals, 10 seeds)...", flush=True)
    s3_seeds = list(range(8301, 8311))
    s3_budget = 150
    s3_problems = ["spring", "vessel", "beam", "g08"]
    s3_solvers = ["libga_cbo", "libga_clshade", "optuna_tpe_cons", "scipy_de_cons"]
    suite3_rows: List[Dict[str, Any]] = []

    for pname in s3_problems:
        dim, k_cons, lo, hi, fn_c = CONS_SPECS[pname]
        lo_arr = np.array(lo, dtype=np.float64)
        hi_arr = np.array(hi, dtype=np.float64)
        bounds_list = list(zip(lo, hi))
        for seed in s3_seeds:
            for solver_name in s3_solvers:
                unique_calls = 0
                phys_calls = 0
                cache: Dict[Tuple[float, ...], Tuple[float, List[float]]] = {}
                best_feas = False
                best_viol = float("inf")
                best_y = float("inf")
                best_x = None
                best_g: Optional[List[float]] = None

                def _record_best(xv: Tuple[float, ...], obj: float, g: List[float]) -> None:
                    nonlocal best_feas, best_viol, best_y, best_x, best_g
                    viol = sum(v for v in g if v > 0.0)
                    feas = viol <= 0.0
                    better = False
                    if best_x is None:
                        better = True
                    elif feas != best_feas:
                        better = feas
                    elif feas:
                        better = obj < best_y
                    else:
                        better = (viol < best_viol) or (viol == best_viol and obj < best_y)
                    if better:
                        best_feas = feas
                        best_viol = viol
                        best_y = obj
                        best_x = list(xv)
                        best_g = list(g)

                def eval_cached_joint(x_in: Any) -> Tuple[float, List[float]]:
                    nonlocal unique_calls, phys_calls
                    xv = tuple(float(v) for v in x_in)
                    if xv in cache:
                        return cache[xv]
                    if unique_calls >= s3_budget:
                        raise _EvalBudgetStop()
                    obj, g = fn_c(xv)
                    unique_calls += 1
                    phys_calls += 1
                    cache[xv] = (obj, g)
                    _record_best(xv, obj, g)
                    return obj, g

                def eval_direct_joint(x_in: Any) -> Tuple[float, List[float]]:
                    nonlocal unique_calls, phys_calls
                    xv = tuple(float(v) for v in x_in)
                    obj, g = fn_c(xv)
                    phys_calls += 1
                    if xv not in cache:
                        cache[xv] = (obj, g)
                        unique_calls += 1
                    return obj, g

                t0 = time.perf_counter()
                if solver_name == "libga_cbo":
                    opt = libga.ConstrainedBayesOpt(eval_direct_joint, lo_arr, hi_arr, num_constraints=k_cons, seed=seed)
                    opt.run(libga.Budget(s3_budget))
                    require(opt.evaluations == s3_budget and phys_calls == s3_budget, "libga_cbo eval mismatch")
                    best_x = opt.best.tolist()
                    best_y = float(opt.best_score)
                    best_g = opt.best_constraints.tolist()
                    best_feas = bool(opt.has_feasible)
                    best_viol = float(opt.best_violation)
                elif solver_name == "libga_clshade":
                    opt = libga.ConstrainedLShade(eval_direct_joint, lo_arr, hi_arr, num_constraints=k_cons, seed=seed)
                    opt.run(libga.Budget(s3_budget))
                    require(opt.evaluations == s3_budget and phys_calls == s3_budget, "libga_clshade eval mismatch")
                    best_x = opt.best.tolist()
                    best_y = float(opt.best_score)
                    best_g = opt.best_constraints.tolist()
                    best_feas = bool(opt.has_feasible)
                    best_viol = float(opt.best_violation)
                elif solver_name == "optuna_tpe_cons":
                    sampler = optuna.samplers.TPESampler(
                        seed=seed, multivariate=True,
                        constraints_func=lambda tr: tr.user_attrs["cons"],
                    )
                    st = optuna.create_study(direction="minimize", sampler=sampler)
                    def _obj_opt_c(trial: Any) -> float:
                        nonlocal unique_calls, phys_calls
                        xv = tuple(trial.suggest_float(f"x{i}", lo[i], hi[i]) for i in range(dim))
                        obj, g = fn_c(xv)
                        phys_calls += 1
                        if xv not in cache:
                            cache[xv] = (obj, g)
                            unique_calls += 1
                        _record_best(xv, obj, g)
                        trial.set_user_attr("cons", g)
                        return obj
                    st.optimize(_obj_opt_c, n_trials=s3_budget)
                elif solver_name == "scipy_de_cons":
                    # SciPy evaluates fun(x) and constraints(x) separately on the same candidate x;
                    # caching joint (f(x), g(x)) prevents penalizing SciPy 2x on its evaluation cap.
                    nlc = scipy.optimize.NonlinearConstraint(
                        lambda x_in: np.array(eval_cached_joint(x_in)[1], dtype=np.float64),
                        -np.inf, 0.0,
                    )
                    try:
                        scipy.optimize.differential_evolution(
                            lambda x_in: eval_cached_joint(x_in)[0],
                            bounds_list,
                            constraints=nlc,
                            seed=seed,
                            maxiter=500,
                            popsize=4,
                            polish=False,
                        )
                    except _EvalBudgetStop:
                        pass
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                require(best_x is not None and best_g is not None and 1 <= phys_calls <= s3_budget and 1 <= unique_calls <= phys_calls,
                        f"suite3 {pname}/{solver_name}/s{seed} invalid result")
                suite3_rows.append({
                    "problem": pname,
                    "solver": solver_name,
                    "seed": seed,
                    "budget": s3_budget,
                    "wrapper_evals": phys_calls,
                    "unique_evals": unique_calls,
                    "feasible": bool(best_feas),
                    "best_score": float(best_y),
                    "best_violation": float(best_viol),
                    "best_x": _check_box(best_x, lo, hi),
                    "best_g": [float(v) for v in best_g],
                    "elapsed_ms": round(elapsed_ms, 3),
                })

    # ------------------------------------------------------------------------
    # Suite 4: Multi-Objective (150 evals, 10 seeds, ZDT1-6D & DTLZ2-6D)
    # ------------------------------------------------------------------------
    print("[V8.1] Suite 4: Multi-Objective (150 evals, 10 seeds)...", flush=True)
    s4_seeds = list(range(8401, 8411))
    s4_budget = 150
    s4_problems = ["zdt1_6d", "dtlz2_6d"]
    s4_solvers = ["libga_sa_moead", "libga_moead", "optuna_nsgaii"]
    suite4_rows: List[Dict[str, Any]] = []

    for pname in s4_problems:
        dim, m_obj, lo, hi, hv_ref, fn_mo = MO_SPECS[pname]
        lo_arr = np.array(lo, dtype=np.float64)
        hi_arr = np.array(hi, dtype=np.float64)
        for seed in s4_seeds:
            for solver_name in s4_solvers:
                all_xs: List[List[float]] = []
                all_fs: List[List[float]] = []

                def counted_mo(x_in: Any) -> List[float]:
                    xv = [float(v) for v in x_in]
                    fv = fn_mo(xv)
                    all_xs.append(xv)
                    all_fs.append(fv)
                    return fv

                t0 = time.perf_counter()
                if solver_name == "libga_sa_moead":
                    cfg = libga.SurrogateMoeadConfig()
                    cfg.subproblems = 24
                    opt = libga.SurrogateMoeaD(counted_mo, lo_arr, hi_arr, num_objectives=m_obj, seed=seed, config=cfg)
                    opt.run(libga.Budget(s4_budget))
                    require(opt.evaluations == s4_budget and len(all_fs) == s4_budget, "sa_moead eval mismatch")
                elif solver_name == "libga_moead":
                    cfg = libga.MoeadConfig()
                    cfg.subproblems = 24
                    cfg.neighborhood = 6
                    opt = libga.MoeaD(counted_mo, lo_arr, hi_arr, num_objectives=m_obj, seed=seed, config=cfg)
                    opt.run(libga.Budget(s4_budget))
                    require(opt.evaluations == s4_budget and len(all_fs) == s4_budget, "moead eval mismatch")
                elif solver_name == "optuna_nsgaii":
                    sampler = optuna.samplers.NSGAIISampler(seed=seed, population_size=24)
                    st = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
                    def _obj_nsga(trial: Any) -> Tuple[float, float]:
                        xv = [trial.suggest_float(f"x{i}", lo[i], hi[i]) for i in range(dim)]
                        fv = counted_mo(xv)
                        return fv[0], fv[1]
                    st.optimize(_obj_nsga, n_trials=s4_budget)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                nd_idx = nondominated_2d_indices(all_fs)
                nd_xs = [_check_box(all_xs[i], lo, hi) for i in nd_idx]
                nd_fs = [all_fs[i] for i in nd_idx]
                hv = hypervolume_2d(nd_fs, hv_ref)
                suite4_rows.append({
                    "problem": pname,
                    "solver": solver_name,
                    "seed": seed,
                    "budget": s4_budget,
                    "wrapper_evals": len(all_fs),
                    "all_eval_hv": float(hv),
                    "pareto_count": len(nd_idx),
                    "pareto_x": nd_xs,
                    "pareto_f": nd_fs,
                    "elapsed_ms": round(elapsed_ms, 3),
                })

    # ------------------------------------------------------------------------
    # Suite 5: Combinatorial Routing (TSP & VRPTW) — libga vs Native C++ OR-Tools
    # Uses native RegisterTransitMatrix + RegisterUnaryTransitVector (zero Python callbacks
    # inside OR-Tools search!) and 5 repeated timed runs for EVERY solver.
    # ------------------------------------------------------------------------
    print("[V8.1] Suite 5: Combinatorial Routing (TSP & VRPTW vs native-matrix OR-Tools, 5 reps)...", flush=True)
    tsp_rows: List[Dict[str, Any]] = []
    dataset_sha256: Dict[str, str] = {}

    for name, rel_path, int_dist in TSP_INSTANCES:
        fpath = repo / rel_path
        dataset_sha256[rel_path] = sha256_file(fpath)
        pts = load_tsp_file(fpath)
        coords_np = np.array(pts, dtype=np.float64)
        n = len(pts)
        or_scale = 1 if int_dist else 10000
        dmat = [[0] * n for _ in range(n)]
        for i in range(n):
            xi, yi = pts[i]
            row_i = dmat[i]
            for j in range(i + 1, n):
                d = math.hypot(xi - pts[j][0], yi - pts[j][1])
                iv = int(math.floor(d + 0.5)) if int_dist else int(round(d * or_scale))
                row_i[j] = iv
                dmat[j][i] = iv

        for sec in TSP_BUDGETS_S:
            for sname, n_isl in (("libga_tsp", 1), ("libga_tsp_3isl", 3)):
                for seed in TSP_LIBGA_SEEDS:
                    t0 = time.perf_counter()
                    solver = libga.TspSolver(coords_np, integer_distances=int_dist, seed=seed, islands=n_isl)
                    t_solve0 = time.perf_counter()
                    solver.run(libga.Budget.from_seconds(sec))
                    t_end = time.perf_counter()
                    tour = [int(v) for v in solver.best.tolist()]
                    length = verify_tsp_tour(pts, tour, int_dist)
                    require(abs(length - float(solver.best_score)) <= 1e-6 * max(1.0, length),
                            f"TSP length mismatch on {name}")
                    tsp_rows.append({
                        "instance": name,
                        "dataset": rel_path,
                        "integer_distances": int_dist,
                        "budget_s": sec,
                        "solver": sname,
                        "seed": seed,
                        "tour_length": float(length),
                        "solve_ms": round((t_end - t_solve0) * 1000.0, 3),
                        "elapsed_ms": round((t_end - t0) * 1000.0, 3),
                        "tour": tour,
                    })

            # OR-Tools Routing: 5 repeated timed runs using NATIVE C++ RegisterTransitMatrix
            for rep in TSP_ORTOOLS_REPS:
                t0 = time.perf_counter()
                mgr = pywrapcp.RoutingIndexManager(n, 1, 0)
                routing = pywrapcp.RoutingModel(mgr)
                cb_idx = routing.RegisterTransitMatrix(dmat)
                routing.SetArcCostEvaluatorOfAllVehicles(cb_idx)
                sp = pywrapcp.DefaultRoutingSearchParameters()
                sp.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
                sp.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
                sp.time_limit.FromMilliseconds(int(round(sec * 1000)))
                t_solve0 = time.perf_counter()
                assignment = routing.SolveWithParameters(sp)
                t_end = time.perf_counter()
                require(assignment is not None, f"OR-Tools failed to solve TSP {name}")
                or_tour: List[int] = []
                idx = routing.Start(0)
                while not routing.IsEnd(idx):
                    or_tour.append(int(mgr.IndexToNode(idx)))
                    idx = assignment.Value(routing.NextVar(idx))
                or_len = verify_tsp_tour(pts, or_tour, int_dist)
                tsp_rows.append({
                    "instance": name,
                    "dataset": rel_path,
                    "integer_distances": int_dist,
                    "budget_s": sec,
                    "solver": "ortools_gls",
                    "seed": rep,
                    "tour_length": float(or_len),
                    "solve_ms": round((t_end - t_solve0) * 1000.0, 3),
                    "elapsed_ms": round((t_end - t0) * 1000.0, 3),
                    "tour": or_tour,
                })

    # VRPTW vs Native-Matrix OR-Tools (5 reps each)
    vrptw_rows: List[Dict[str, Any]] = []
    for name, rel_path in VRPTW_INSTANCES:
        fpath = repo / rel_path
        dataset_sha256[rel_path] = sha256_file(fpath)
        cap, depot, custs = load_vrptw_file(fpath)
        depot_np = np.array(depot, dtype=np.float64)
        custs_np = np.array(custs, dtype=np.float64)
        n_nodes = len(custs) + 1
        all_nodes = [depot] + custs
        SCALE = 10000
        dist_int = [[0] * n_nodes for _ in range(n_nodes)]
        time_int = [[0] * n_nodes for _ in range(n_nodes)]
        for i in range(n_nodes):
            svc_i = all_nodes[i][5]
            for j in range(n_nodes):
                if i == j:
                    continue
                d = math.hypot(all_nodes[i][0] - all_nodes[j][0], all_nodes[i][1] - all_nodes[j][1])
                dist_int[i][j] = int(round(d * SCALE))
                time_int[i][j] = int(math.ceil((d + svc_i) * SCALE))
        demands = [int(round(nd[2])) for nd in all_nodes]
        tw_lo = [int(math.ceil(nd[3] * SCALE)) for nd in all_nodes]
        tw_hi = [int(math.floor(nd[4] * SCALE)) for nd in all_nodes]
        horizon = int(math.floor(depot[4] * SCALE))

        for sec in VRPTW_BUDGETS_S:
            for seed in VRPTW_LIBGA_SEEDS:
                t0 = time.perf_counter()
                solver = libga.VrpTwSolver(depot_np, custs_np, capacity=cap, seed=seed)
                t_solve0 = time.perf_counter()
                solver.run(libga.Budget.from_seconds(sec))
                t_end = time.perf_counter()
                sol = solver.decoded_solution()
                routes = [[int(u) for u in r] for r in sol["routes"]]
                dist_v, tw_v, feas_v = verify_vrptw_routes(cap, depot, custs, routes)
                vrptw_rows.append({
                    "instance": name,
                    "dataset": rel_path,
                    "budget_s": sec,
                    "solver": "libga_vrptw",
                    "seed": seed,
                    "distance": float(dist_v),
                    "time_warp": float(tw_v),
                    "feasible": bool(feas_v),
                    "num_routes": len(routes),
                    "solve_ms": round((t_end - t_solve0) * 1000.0, 3),
                    "elapsed_ms": round((t_end - t0) * 1000.0, 3),
                    "routes": routes,
                })

            for rep in VRPTW_ORTOOLS_REPS:
                t0 = time.perf_counter()
                n_veh = len(custs)
                mgr = pywrapcp.RoutingIndexManager(n_nodes, n_veh, 0)
                routing = pywrapcp.RoutingModel(mgr)

                dist_idx = routing.RegisterTransitMatrix(dist_int)
                routing.SetArcCostEvaluatorOfAllVehicles(dist_idx)

                dem_idx = routing.RegisterUnaryTransitVector(demands)
                routing.AddDimensionWithVehicleCapacity(dem_idx, 0, [cap] * n_veh, True, "Capacity")

                time_idx = routing.RegisterTransitMatrix(time_int)
                routing.AddDimension(time_idx, horizon, horizon, False, "Time")
                time_dim = routing.GetDimensionOrDie("Time")
                for loc in range(1, n_nodes):
                    idx = mgr.NodeToIndex(loc)
                    time_dim.CumulVar(idx).SetRange(tw_lo[loc], tw_hi[loc])
                for v in range(n_veh):
                    time_dim.CumulVar(routing.Start(v)).SetRange(tw_lo[0], tw_hi[0])
                    time_dim.CumulVar(routing.End(v)).SetRange(tw_lo[0], tw_hi[0])

                sp = pywrapcp.DefaultRoutingSearchParameters()
                sp.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
                sp.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
                sp.time_limit.FromMilliseconds(int(round(sec * 1000)))
                t_solve0 = time.perf_counter()
                assignment = routing.SolveWithParameters(sp)
                t_end = time.perf_counter()
                require(assignment is not None, f"OR-Tools failed VRPTW {name}")
                or_routes: List[List[int]] = []
                for v in range(n_veh):
                    idx = routing.Start(v)
                    r_nodes: List[int] = []
                    while not routing.IsEnd(idx):
                        nd = int(mgr.IndexToNode(idx))
                        if nd != 0:
                            r_nodes.append(nd)
                        idx = assignment.Value(routing.NextVar(idx))
                    if r_nodes:
                        or_routes.append(r_nodes)
                dist_v, tw_v, feas_v = verify_vrptw_routes(cap, depot, custs, or_routes)
                vrptw_rows.append({
                    "instance": name,
                    "dataset": rel_path,
                    "budget_s": sec,
                    "solver": "ortools_vrptw",
                    "seed": rep,
                    "distance": float(dist_v),
                    "time_warp": float(tw_v),
                    "feasible": bool(feas_v),
                    "num_routes": len(or_routes),
                    "solve_ms": round((t_end - t_solve0) * 1000.0, 3),
                    "elapsed_ms": round((t_end - t0) * 1000.0, 3),
                    "routes": or_routes,
                })

    # ------------------------------------------------------------------------
    # Suite 6: C++ vs Python Parity, Equal-Work GIL Speedup & Event-Traced Async Python
    # ------------------------------------------------------------------------
    print("[V8.1] Suite 6: C++ Parity, Equal-Work GIL Release & Event-Traced Async Python...", flush=True)
    cpp_parity_src = r"""
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
struct Ackley10 {
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s1 = 0.0, s2 = 0.0;
        const double tp = 2.0 * 3.14159265358979323846;
        for (std::size_t i = 0; i < 10; ++i) { s1 += x[i] * x[i]; s2 += std::cos(tp * x[i]); }
        return -20.0 * std::exp(-0.2 * std::sqrt(s1 / 10.0)) - std::exp(s2 / 10.0) + 20.0 + std::exp(1.0);
    }
};
struct Hartmann6 {
    std::size_t size() const noexcept { return 6; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        static constexpr double alpha[4] = {1.0, 1.2, 3.0, 3.2};
        static constexpr double A[4][6] = {
            {10.0, 3.0, 17.0, 3.5, 1.7, 8.0},
            {0.05, 10.0, 17.0, 0.1, 8.0, 14.0},
            {3.0, 3.5, 1.7, 10.0, 17.0, 8.0},
            {17.0, 8.0, 0.05, 10.0, 0.1, 14.0},
        };
        static constexpr double P[4][6] = {
            {0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886},
            {0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991},
            {0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650},
            {0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381},
        };
        double tot = 0.0;
        for (int i = 0; i < 4; ++i) {
            double s = 0.0;
            for (int j = 0; j < 6; ++j) { double d = x[j] - P[i][j]; s += A[i][j] * d * d; }
            tot -= alpha[i] * std::exp(-s);
        }
        return tot;
    }
};
int main() {
    Ackley10 a10;
    auto t0 = std::chrono::steady_clock::now();
    ga::real::LShade<const Ackley10> ls(a10, 8601);
    ga::Budget b1(2000);
    ls.run(b1);
    double ls_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    Hartmann6 h6;
    auto t1 = std::chrono::steady_clock::now();
    ga::surrogate::BayesOpt<const Hartmann6> bo(h6, 8601);
    ga::Budget b2(100);
    bo.run(b2);
    double bo_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

    std::cout << std::setprecision(17)
              << "{\"lshade_score\":" << ls.best_score() << ",\"lshade_ms\":" << ls_ms
              << ",\"bo_score\":" << bo.best_score() << ",\"bo_ms\":" << bo_ms << "}\n";
    return 0;
}
"""
    cxx = os.environ.get("CXX", "clang++")
    with tempfile.TemporaryDirectory(prefix="libga-v81-cpp-") as td:
        src_p = Path(td) / "parity.cpp"
        bin_p = Path(td) / "parity"
        src_p.write_text(cpp_parity_src)
        subprocess.run(
            [cxx, "-std=c++17", "-O3", f"-I{repo / 'include'}", str(src_p), "-o", str(bin_p)],
            check=True,
        )
        cpp_out = json.loads(subprocess.check_output([str(bin_p)], text=True))

    t0 = time.perf_counter()
    py_ls = libga.LShade(eval_ackley10, np.full(10, -5.0), np.full(10, 5.0), seed=8601)
    py_ls.run(libga.Budget(2000))
    py_ls_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    py_bo = libga.BayesOpt(eval_hartmann6, np.zeros(6), np.ones(6), seed=8601)
    py_bo.run(libga.Budget(100))
    py_bo_ms = (time.perf_counter() - t1) * 1000.0

    # 6b. Equal-WORK GIL release computational scaling: 4 x TspSolver(a280, fixed Budget(10_000_000)) seq vs 4 Python threads
    a280_pts = np.array(load_tsp_file(repo / "benchmarks/data/a280.txt"), dtype=np.float64)
    gil_work = 10000000
    t0 = time.perf_counter()
    seq_scores = []
    for k in range(4):
        s = libga.TspSolver(a280_pts, integer_distances=True, seed=8610 + k)
        s.run(libga.Budget(gil_work))
        seq_scores.append(float(s.best_score))
    gil_seq_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    par_scores = [0.0] * 4
    def _run_tsp_thr(idx: int) -> None:
        s = libga.TspSolver(a280_pts, integer_distances=True, seed=8610 + idx)
        s.run(libga.Budget(gil_work))
        par_scores[idx] = float(s.best_score)
    threads = [threading.Thread(target=_run_tsp_thr, args=(k,)) for k in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    gil_par_ms = (time.perf_counter() - t0) * 1000.0
    require(seq_scores == par_scores, "fixed-work 4-thread TSP scores must be bit-identical to sequential!")

    # 6c. Event-traced Python ThreadPoolExecutor Sync vs Async Token BatchBayesOpt
    # Identical admissibility rule (worker_finish_ms <= T_ms), windowed [0, T] utilization,
    # and deterministic per-seed PRNG 25% slow Bernoulli schedule.
    lo6, hi6 = np.zeros(6), np.ones(6)
    py_async_rows: List[Dict[str, Any]] = []
    T_ms = 120.0
    budget_s = T_ms / 1000.0
    for seed in range(8621, 8626):
        for mode in ("sync_pool", "async_tokens"):
            cfg = libga.BatchBayesOptConfig()
            cfg.batch_size = 4
            cfg.max_in_flight = 4
            cfg.init_samples = 8
            opt = libga.BatchBayesOpt(None, lo6, hi6, seed=seed, config=cfg)
            job_idx = 0
            events: List[List[Any]] = []
            t_start = time.perf_counter()

            def _sim_eval(x_list: List[float], idx: int, _sd: int = seed) -> Tuple[int, int, float, float, float, List[float]]:
                st_ms = (time.perf_counter() - t_start) * 1000.0
                slow = async_job_is_slow(_sd, idx)
                time.sleep(0.020 if slow else 0.001)
                sc = eval_hartmann6(x_list)
                fin_ms = (time.perf_counter() - t_start) * 1000.0
                return idx, slow, round(st_ms, 4), round(fin_ms, 4), float(sc), x_list

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                if mode == "sync_pool":
                    while (time.perf_counter() - t_start) < budget_s:
                        X = opt.ask(4)
                        futs = []
                        for i in range(X.shape[0]):
                            futs.append(ex.submit(_sim_eval, X[i].tolist(), job_idx))
                            job_idx += 1
                        batch_scores = []
                        for fut in futs:
                            idx_e, slow_e, st_ms, fin_ms, sc, xl = fut.result()
                            events.append([idx_e, slow_e, st_ms, fin_ms, sc, xl])
                            batch_scores.append(sc)
                        # Only commit slots while within window; if any finished after T, still close batch cleanly
                        if (time.perf_counter() - t_start) <= budget_s:
                            opt.tell_batch(X, np.array(batch_scores, dtype=np.float64))
                        else:
                            opt.cancel_ask()
                else:
                    in_flight: Dict[concurrent.futures.Future, Any] = {}
                    while (time.perf_counter() - t_start) < budget_s and len(in_flight) < 4:
                        tok, xv = opt.ask_async()
                        if not tok.valid():
                            break
                        in_flight[ex.submit(_sim_eval, xv.tolist(), job_idx)] = tok
                        job_idx += 1
                    while in_flight:
                        done_set, _ = concurrent.futures.wait(
                            in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                        )
                        for fut in done_set:
                            tok = in_flight.pop(fut)
                            idx_e, slow_e, st_ms, fin_ms, sc, xl = fut.result()
                            events.append([idx_e, slow_e, st_ms, fin_ms, sc, xl])
                            if fin_ms <= T_ms:
                                opt.try_tell(tok, sc)
                                if (time.perf_counter() - t_start) < budget_s:
                                    tok2, xv2 = opt.ask_async()
                                    if tok2.valid() and (time.perf_counter() - t_start) < budget_s:
                                        in_flight[ex.submit(_sim_eval, xv2.tolist(), job_idx)] = tok2
                                        job_idx += 1
                                    elif tok2.valid():
                                        opt.cancel(tok2)
                            else:
                                opt.cancel(tok)
                    opt.cancel_all_async()
            total_ms = (time.perf_counter() - t_start) * 1000.0
            events.sort(key=lambda e: e[0])
            adm = [e for e in events if e[3] <= T_ms]
            require(len(adm) >= 1, f"suite6c {mode}/s{seed} produced 0 admissible events")
            best_ev = min(adm, key=lambda e: e[4])
            win_busy = sum(max(0.0, min(e[3], T_ms) - min(e[2], T_ms)) for e in events)
            win_util = min(1.0, win_busy / (4.0 * T_ms))
            py_async_rows.append({
                "seed": seed,
                "mode": mode,
                "budget_ms": T_ms,
                "done_le_T": len(adm),
                "total_events": len(events),
                "admissible_best_score": float(best_ev[4]),
                "admissible_best_x": best_ev[5],
                "elapsed_ms": round(total_ms, 3),
                "window_util": round(win_util, 4),
                "events": events,
            })

    lshade_cpp_ms = round(float(cpp_out["lshade_ms"]), 3)
    lshade_py_ms = round(py_ls_ms, 3)
    bo_cpp_ms = round(float(cpp_out["bo_ms"]), 3)
    bo_py_ms = round(py_bo_ms, 3)

    suite6 = {
        "cpp_vs_py_parity": {
            "lshade_ackley10_2000": {
                "seed": 8601,
                "evals": 2000,
                "cpp_score": float(cpp_out["lshade_score"]),
                "py_score": float(py_ls.best_score),
                "abs_diff": abs(float(cpp_out["lshade_score"]) - float(py_ls.best_score)),
                "py_best_x": py_ls.best.tolist(),
                "cpp_ms": lshade_cpp_ms,
                "py_ms": lshade_py_ms,
                "delta_us_per_eval": round((lshade_py_ms - lshade_cpp_ms) * 1000.0 / 2000.0, 3),
            },
            "bayesopt_hartmann6_100": {
                "seed": 8601,
                "evals": 100,
                "cpp_score": float(cpp_out["bo_score"]),
                "py_score": float(py_bo.best_score),
                "abs_diff": abs(float(cpp_out["bo_score"]) - float(py_bo.best_score)),
                "py_best_x": py_bo.best.tolist(),
                "cpp_ms": bo_cpp_ms,
                "py_ms": bo_py_ms,
                "delta_us_per_eval": round((bo_py_ms - bo_cpp_ms) * 1000.0 / 100.0, 3),
            },
        },
        "gil_release_tsp_4x_a280_fixed_work": {
            "work_per_solver": gil_work,
            "seq_4x_ms": round(gil_seq_ms, 3),
            "par_4x_ms": round(gil_par_ms, 3),
            "wallclock_speedup": round(gil_seq_ms / max(1e-9, gil_par_ms), 3),
            "seq_scores": seq_scores,
            "par_scores": par_scores,
        },
        "py_async_bimodal": py_async_rows,
    }

    cxx_ver = subprocess.check_output([cxx, "--version"], text=True).splitlines()[0].strip()
    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "headers_digest": compute_headers_digest(repo),
            "python_bindings_digest": compute_python_bindings_digest(repo),
            "extension_sha256": ext_sha256,
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_sha256": dataset_sha256,
            "platform": f"{platform.system()} {platform.machine()}",
            "compiler": cxx_ver,
            "versions": {
                "libga": libga.__version__,
                "python": sys.version.split()[0],
                "nanobind": nb_ver,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "optuna": optuna.__version__,
                "ortools": ortools.__version__,
                "torch": torch.__version__,
            },
        },
        "suite1_expensive_100": suite1_rows,
        "suite2_dfree_2000": suite2_rows,
        "suite3_constrained_150": suite3_rows,
        "suite4_multiobj_150": suite4_rows,
        "suite5_tsp": tsp_rows,
        "suite5_vrptw": vrptw_rows,
        "suite6_binding_runtime": suite6,
    }


# ============================================================================
# Pure-stdlib Independent Verifier (--check, safe under python3 -O)
# ============================================================================

def verify_results(data: Dict[str, Any], repo: Path) -> None:
    require(isinstance(data, dict), "results.json must be a JSON object")
    require(data.get("schema_version") == SCHEMA_VERSION,
            f"schema_version mismatch: {data.get('schema_version')} != {SCHEMA_VERSION}")

    prov = data.get("provenance")
    require(isinstance(prov, dict), "missing provenance")
    require(prov.get("headers_digest") == compute_headers_digest(repo),
            "headers_digest mismatch vs include/ on disk")
    require(prov.get("python_bindings_digest") == compute_python_bindings_digest(repo),
            "python_bindings_digest mismatch vs python/ + pyproject.toml on disk")
    ext_sha = prov.get("extension_sha256")
    require(isinstance(ext_sha, str) and len(ext_sha) == 64, "missing/invalid extension_sha256")
    require(prov.get("script_sha256") == sha256_file(repo / "benchmarks/v8_1/report.py"),
            "script_sha256 mismatch vs benchmarks/v8_1/report.py on disk")

    ds_map = prov.get("dataset_sha256")
    require(isinstance(ds_map, dict) and set(ds_map.keys()) == set(EXPECTED_ROUTING_DATASETS),
            "dataset_sha256 manifest mismatch vs canonical 7 routing datasets")
    for rel in EXPECTED_ROUTING_DATASETS:
        p = repo / rel
        require(p.is_file(), f"missing routing dataset {rel}")
        require(sha256_file(p) == ds_map[rel], f"dataset SHA-256 mismatch on {rel}")

    def _check_cont_suite(rows: Any, expected_probs: Sequence[str], expected_solvers: Sequence[str],
                          expected_seeds: Sequence[int], expected_budget: int, label: str, exact_budget: bool) -> None:
        require(isinstance(rows, list), f"{label} must be a list")
        expected_keys = {(p, s, sd) for p in expected_probs for s in expected_solvers for sd in expected_seeds}
        require(len(rows) == len(expected_keys), f"{label} row count {len(rows)} != {len(expected_keys)}")
        seen = set()
        for r in rows:
            p, s, sd = r["problem"], r["solver"], r["seed"]
            require(is_strict_int(sd), f"{label} non-int seed {sd!r}")
            key = (p, s, sd)
            require(key in expected_keys and key not in seen, f"{label} invalid/dup key {key}")
            seen.add(key)
            require(is_strict_int(r["budget"]) and r["budget"] == expected_budget, f"{label} budget mismatch on {key}")
            we = r["wrapper_evals"]
            require(is_strict_int(we) and (we == expected_budget if exact_budget else 1 <= we <= expected_budget),
                    f"{label} invalid wrapper_evals={we!r} on {key}")
            require(is_strict_num(r["elapsed_ms"]) and r["elapsed_ms"] > 0.0,
                    f"{label} non-positive elapsed_ms on {key}")
            dim, lo, hi, fn = CONT_SPECS[p]
            bx = r["best_x"]
            require(isinstance(bx, list) and len(bx) == dim, f"{label} best_x dim mismatch on {key}")
            for v, a, b in zip(bx, lo, hi):
                require(is_strict_num(v) and a - 1e-12 <= float(v) <= b + 1e-12, f"{label} best_x out of bounds on {key}")
            recomp = fn(bx)
            require(is_strict_num(r["best_score"]), f"{label} non-numeric best_score on {key}")
            rep = float(r["best_score"])
            require(abs(rep - recomp) <= 1e-10 * max(1.0, abs(recomp)),
                    f"{label} witness score mismatch on {key}: reported {rep} != recomputed {recomp}")
        require(seen == expected_keys, f"{label} missing expected keys")

    _check_cont_suite(
        data.get("suite1_expensive_100"),
        ("hartmann6", "ackley10", "rosenbrock10"),
        ("libga_bo", "libga_sa_sepcma", "libga_sa_lshade", "optuna_gp", "optuna_tpe", "scipy_de"),
        tuple(range(8101, 8111)),
        100,
        "suite1",
        True,
    )
    _check_cont_suite(
        data.get("suite2_dfree_2000"),
        ("ackley10", "rosenbrock10", "rastrigin10"),
        ("libga_lshade", "libga_sepcma", "scipy_de", "scipy_da", "optuna_cmaes"),
        tuple(range(8201, 8211)),
        2000,
        "suite2",
        False,
    )

    # Suite 3: Constrained Engineering
    s3 = data.get("suite3_constrained_150")
    s3_keys = {(p, s, sd) for p in ("spring", "vessel", "beam", "g08")
               for s in ("libga_cbo", "libga_clshade", "optuna_tpe_cons", "scipy_de_cons")
               for sd in range(8301, 8311)}
    require(isinstance(s3, list) and len(s3) == len(s3_keys), "suite3 row count mismatch")
    seen3 = set()
    for r in s3:
        require(is_strict_int(r["seed"]), f"suite3 non-int seed {r['seed']!r}")
        key = (r["problem"], r["solver"], r["seed"])
        require(key in s3_keys and key not in seen3, f"suite3 invalid/dup key {key}")
        seen3.add(key)
        require(is_strict_int(r["budget"]) and r["budget"] == 150, f"suite3 budget invalid on {key}")
        we = r["wrapper_evals"]
        ue = r["unique_evals"]
        require(is_strict_int(we) and 1 <= we <= 150, f"suite3 invalid wrapper_evals={we!r} on {key}")
        require(is_strict_int(ue) and 1 <= ue <= we, f"suite3 invalid unique_evals={ue!r} on {key}")
        require(is_strict_num(r["elapsed_ms"]) and r["elapsed_ms"] > 0.0, f"suite3 elapsed_ms <= 0 on {key}")
        require(isinstance(r["feasible"], bool), f"suite3 non-bool feasible on {key}")
        dim, k_cons, lo, hi, fn_c = CONS_SPECS[r["problem"]]
        bx, bg = r["best_x"], r["best_g"]
        require(isinstance(bx, list) and len(bx) == dim and isinstance(bg, list) and len(bg) == k_cons,
                f"suite3 dim mismatch on {key}")
        for v, a, b in zip(bx, lo, hi):
            require(is_strict_num(v) and a - 1e-12 <= float(v) <= b + 1e-12, f"suite3 best_x out of bounds on {key}")
        obj_r, g_r = fn_c(bx)
        require(is_strict_num(r["best_score"]) and abs(float(r["best_score"]) - obj_r) <= 1e-9 * max(1.0, abs(obj_r)),
                f"suite3 witness objective mismatch on {key}")
        for gv, gr in zip(bg, g_r):
            require(is_strict_num(gv) and abs(float(gv) - gr) <= 1e-8 * max(1.0, abs(gr)),
                    f"suite3 witness constraint mismatch on {key}")
        viol_r = sum(v for v in g_r if v > 0.0)
        feas_r = viol_r <= 0.0
        require(r["feasible"] is feas_r, f"suite3 feasibility flag mismatch on {key}")
        require(is_strict_num(r["best_violation"]) and abs(float(r["best_violation"]) - viol_r) <= 1e-8 * max(1.0, viol_r),
                f"suite3 violation mismatch on {key}")
    require(seen3 == s3_keys, "suite3 missing expected keys")

    # Suite 4: Multi-Objective
    s4 = data.get("suite4_multiobj_150")
    s4_keys = {(p, s, sd) for p in ("zdt1_6d", "dtlz2_6d")
               for s in ("libga_sa_moead", "libga_moead", "optuna_nsgaii")
               for sd in range(8401, 8411)}
    require(isinstance(s4, list) and len(s4) == len(s4_keys), "suite4 row count mismatch")
    seen4 = set()
    for r in s4:
        require(is_strict_int(r["seed"]), f"suite4 non-int seed {r['seed']!r}")
        key = (r["problem"], r["solver"], r["seed"])
        require(key in s4_keys and key not in seen4, f"suite4 invalid/dup key {key}")
        seen4.add(key)
        require(is_strict_int(r["budget"]) and r["budget"] == 150, f"suite4 budget mismatch on {key}")
        require(is_strict_int(r["wrapper_evals"]) and r["wrapper_evals"] == 150, f"suite4 evals mismatch on {key}")
        require(is_strict_num(r["elapsed_ms"]) and r["elapsed_ms"] > 0.0, f"suite4 elapsed_ms <= 0 on {key}")
        dim, m_obj, lo, hi, hv_ref, fn_mo = MO_SPECS[r["problem"]]
        px, pf = r["pareto_x"], r["pareto_f"]
        require(is_strict_int(r["pareto_count"]) and isinstance(px, list) and isinstance(pf, list),
                f"suite4 malformed pareto on {key}")
        require(len(px) == len(pf) == r["pareto_count"] and 1 <= len(px) <= r["wrapper_evals"],
                f"suite4 pareto count out of range on {key}")
        seen_pf = set()
        for xw, fw in zip(px, pf):
            require(isinstance(xw, list) and len(xw) == dim and isinstance(fw, list) and len(fw) == m_obj,
                    f"suite4 witness shape mismatch on {key}")
            for v, a, b in zip(xw, lo, hi):
                require(is_strict_num(v) and a - 1e-12 <= float(v) <= b + 1e-12, f"suite4 pareto_x out of bounds on {key}")
            fr = fn_mo(xw)
            for a, b in zip(fw, fr):
                require(is_strict_num(a) and abs(float(a) - b) <= 1e-10 * max(1.0, abs(b)),
                        f"suite4 pareto_f mismatch on {key}")
            ft = (float(fw[0]), float(fw[1]))
            require(ft not in seen_pf, f"suite4 duplicate pareto_f point on {key}")
            seen_pf.add(ft)
        nd_chk = nondominated_2d_indices(pf)
        require(len(nd_chk) == len(pf), f"suite4 dominated point in pareto_f on {key}")
        hv_r = hypervolume_2d(pf, hv_ref)
        require(is_strict_num(r["all_eval_hv"]) and abs(float(r["all_eval_hv"]) - hv_r) <= 1e-10 * max(1.0, hv_r),
                f"suite4 HV mismatch on {key}: reported {r['all_eval_hv']} != recomputed {hv_r}")
    require(seen4 == s4_keys, "suite4 missing expected keys")

    # Suite 5: Exact Canonical TSP & VRPTW Matrices (Codex P1 #7)
    expected_tsp_keys = set()
    tsp_meta: Dict[str, Tuple[str, bool]] = {}
    for inst, rel, int_d in TSP_INSTANCES:
        tsp_meta[inst] = (rel, int_d)
        for sec in TSP_BUDGETS_S:
            for sname in ("libga_tsp", "libga_tsp_3isl"):
                for sd in TSP_LIBGA_SEEDS:
                    expected_tsp_keys.add((inst, sec, sname, sd))
            for rep in TSP_ORTOOLS_REPS:
                expected_tsp_keys.add((inst, sec, "ortools_gls", rep))

    s5_tsp = data.get("suite5_tsp")
    require(isinstance(s5_tsp, list) and len(s5_tsp) == len(expected_tsp_keys),
            f"suite5_tsp row count {len(s5_tsp) if isinstance(s5_tsp, list) else -1} != {len(expected_tsp_keys)}")
    tsp_cache: Dict[str, List[Tuple[float, float]]] = {}
    seen_tsp = set()
    for r in s5_tsp:
        require(is_strict_int(r["seed"]), f"suite5_tsp non-int seed {r['seed']!r}")
        key = (r["instance"], r["budget_s"], r["solver"], r["seed"])
        require(key in expected_tsp_keys and key not in seen_tsp, f"suite5_tsp unexpected/dup key {key}")
        seen_tsp.add(key)
        exp_rel, exp_int = tsp_meta[r["instance"]]
        require(r["dataset"] == exp_rel, f"suite5_tsp dataset mismatch on {key}")
        require(isinstance(r["integer_distances"], bool) and r["integer_distances"] is exp_int,
                f"suite5_tsp integer_distances mismatch on {key}")
        if exp_rel not in tsp_cache:
            tsp_cache[exp_rel] = load_tsp_file(repo / exp_rel)
        length = verify_tsp_tour(tsp_cache[exp_rel], r["tour"], exp_int)
        require(is_strict_num(r["tour_length"]) and abs(float(r["tour_length"]) - length) <= 1e-9 * max(1.0, length),
                f"suite5_tsp tour_length mismatch on {key}: reported {r['tour_length']} != recomputed {length}")
        require(is_strict_num(r["solve_ms"]) and r["solve_ms"] > 0.0, f"suite5_tsp non-positive solve_ms on {key}")
        require(is_strict_num(r["elapsed_ms"]) and r["elapsed_ms"] >= r["solve_ms"],
                f"suite5_tsp invalid elapsed_ms on {key}")
    require(seen_tsp == expected_tsp_keys, "suite5_tsp missing expected keys")

    expected_vrp_keys = set()
    vrp_meta: Dict[str, str] = {}
    for inst, rel in VRPTW_INSTANCES:
        vrp_meta[inst] = rel
        for sec in VRPTW_BUDGETS_S:
            for sd in VRPTW_LIBGA_SEEDS:
                expected_vrp_keys.add((inst, sec, "libga_vrptw", sd))
            for rep in VRPTW_ORTOOLS_REPS:
                expected_vrp_keys.add((inst, sec, "ortools_vrptw", rep))

    s5_vrp = data.get("suite5_vrptw")
    require(isinstance(s5_vrp, list) and len(s5_vrp) == len(expected_vrp_keys),
            f"suite5_vrptw row count mismatch")
    vrp_cache: Dict[str, Tuple[int, List[float], List[List[float]]]] = {}
    seen_vrp = set()
    for r in s5_vrp:
        require(is_strict_int(r["seed"]), f"suite5_vrptw non-int seed {r['seed']!r}")
        key = (r["instance"], r["budget_s"], r["solver"], r["seed"])
        require(key in expected_vrp_keys and key not in seen_vrp, f"suite5_vrptw unexpected/dup key {key}")
        seen_vrp.add(key)
        exp_rel = vrp_meta[r["instance"]]
        require(r["dataset"] == exp_rel, f"suite5_vrptw dataset mismatch on {key}")
        if exp_rel not in vrp_cache:
            vrp_cache[exp_rel] = load_vrptw_file(repo / exp_rel)
        cap, depot, custs = vrp_cache[exp_rel]
        dist_v, tw_v, feas_v = verify_vrptw_routes(cap, depot, custs, r["routes"])
        require(is_strict_num(r["distance"]) and abs(float(r["distance"]) - dist_v) <= 1e-8 * max(1.0, dist_v),
                f"suite5_vrptw distance mismatch on {key}: reported {r['distance']} != recomputed {dist_v}")
        require(is_strict_num(r["time_warp"]) and abs(float(r["time_warp"]) - tw_v) <= 1e-8 * max(1.0, tw_v),
                f"suite5_vrptw time_warp mismatch on {key}")
        require(isinstance(r["feasible"], bool) and r["feasible"] is feas_v, f"suite5_vrptw feasible mismatch on {key}")
        require(is_strict_int(r["num_routes"]) and r["num_routes"] == len(r["routes"]),
                f"suite5_vrptw num_routes mismatch on {key}")
        require(is_strict_num(r["solve_ms"]) and r["solve_ms"] > 0.0, f"suite5_vrptw non-positive solve_ms on {key}")
        require(is_strict_num(r["elapsed_ms"]) and r["elapsed_ms"] >= r["solve_ms"],
                f"suite5_vrptw invalid elapsed_ms on {key}")
    require(seen_vrp == expected_vrp_keys, "suite5_vrptw missing expected keys")

    # Suite 6: C++ parity, Equal-Work GIL Release & Event-Traced Async Python (Codex P1 #8 & #9)
    s6 = data.get("suite6_binding_runtime")
    require(isinstance(s6, dict), "missing suite6_binding_runtime")
    par = s6["cpp_vs_py_parity"]
    for label, prob_name, exp_evals in (
        ("lshade_ackley10_2000", "ackley10", 2000),
        ("bayesopt_hartmann6_100", "hartmann6", 100),
    ):
        ent = par[label]
        require(is_strict_int(ent["seed"]) and ent["seed"] == 8601, f"suite6 {label} seed mismatch")
        require(is_strict_int(ent["evals"]) and ent["evals"] == exp_evals, f"suite6 {label} evals mismatch")
        require(is_strict_num(ent["cpp_ms"]) and ent["cpp_ms"] > 0.0, f"suite6 {label} invalid cpp_ms")
        require(is_strict_num(ent["py_ms"]) and ent["py_ms"] > 0.0, f"suite6 {label} invalid py_ms")
        exp_delta = round((float(ent["py_ms"]) - float(ent["cpp_ms"])) * 1000.0 / float(exp_evals), 3)
        require(is_strict_num(ent["delta_us_per_eval"]) and abs(float(ent["delta_us_per_eval"]) - exp_delta) <= 0.002,
                f"suite6 {label} delta_us_per_eval formula mismatch: {ent['delta_us_per_eval']} != {exp_delta}")
        dim, lo, hi, fn = CONT_SPECS[prob_name]
        bx = ent["py_best_x"]
        require(isinstance(bx, list) and len(bx) == dim, f"suite6 {label} py_best_x dim mismatch")
        for v, a, b in zip(bx, lo, hi):
            require(is_strict_num(v) and a - 1e-12 <= float(v) <= b + 1e-12, f"suite6 {label} py_best_x out of bounds")
        recomp = fn(bx)
        require(is_strict_num(ent["py_score"]) and abs(float(ent["py_score"]) - recomp) <= 1e-12 * max(1.0, abs(recomp)),
                f"suite6 {label} py_score mismatch vs recomputed")
        adiff = abs(float(ent["cpp_score"]) - float(ent["py_score"]))
        require(is_strict_num(ent["abs_diff"]) and abs(float(ent["abs_diff"]) - adiff) <= 1e-14,
                f"suite6 {label} abs_diff tampered")
        require(adiff <= 1e-12, f"suite6 {label} C++ vs Python score drift {adiff} > 1e-12")

    gil = s6["gil_release_tsp_4x_a280_fixed_work"]
    require(is_strict_int(gil["work_per_solver"]) and gil["work_per_solver"] == 10000000, "suite6 GIL work mismatch")
    require(is_strict_num(gil["seq_4x_ms"]) and gil["seq_4x_ms"] > 0.0, "suite6 GIL seq_4x_ms invalid")
    require(is_strict_num(gil["par_4x_ms"]) and gil["par_4x_ms"] > 0.0, "suite6 GIL par_4x_ms invalid")
    exp_sp = round(float(gil["seq_4x_ms"]) / float(gil["par_4x_ms"]), 3)
    require(is_strict_num(gil["wallclock_speedup"]) and abs(float(gil["wallclock_speedup"]) - exp_sp) <= 0.002,
            "suite6 GIL wallclock_speedup formula mismatch")
    require(isinstance(gil["seq_scores"], list) and len(gil["seq_scores"]) == 4
            and gil["seq_scores"] == gil["par_scores"],
            "suite6 GIL fixed-work seq vs par scores must match identically across all 4 solvers")

    # Suite 6c: Full per-event verification of sync vs async ThreadPoolExecutor runs
    py_a = s6["py_async_bimodal"]
    exp_a_keys = {(sd, m) for sd in range(8621, 8626) for m in ("sync_pool", "async_tokens")}
    require(isinstance(py_a, list) and len(py_a) == len(exp_a_keys), "suite6 py_async_bimodal row count mismatch")
    seen_a = set()
    for r in py_a:
        require(is_strict_int(r["seed"]), f"suite6 py_async non-int seed {r['seed']!r}")
        key = (r["seed"], r["mode"])
        require(key in exp_a_keys and key not in seen_a, f"suite6 py_async invalid/dup key {key}")
        seen_a.add(key)
        T_ms = float(r["budget_ms"])
        require(T_ms == 120.0, f"suite6 py_async budget_ms mismatch on {key}")
        require(is_strict_num(r["elapsed_ms"]) and r["elapsed_ms"] > 0.0, f"suite6 py_async elapsed_ms invalid on {key}")
        evs = r["events"]
        require(isinstance(evs, list) and len(evs) >= 1, f"suite6 py_async empty events on {key}")
        require(is_strict_int(r["total_events"]) and r["total_events"] == len(evs),
                f"suite6 py_async total_events mismatch on {key}")
        # Verify every event's schedule, latency floor, coordinates, and objective score
        adm_events = []
        win_busy = 0.0
        for idx_i, ev in enumerate(evs):
            require(isinstance(ev, list) and len(ev) == 6, f"suite6 py_async bad event shape on {key}")
            j_idx, slow_flag, st_ms, fin_ms, sc, xl = ev
            require(is_strict_int(j_idx) and j_idx == idx_i, f"suite6 py_async non-contiguous job_idx on {key}")
            require(is_strict_int(slow_flag) and slow_flag == async_job_is_slow(r["seed"], j_idx),
                    f"suite6 py_async slow schedule mismatch on {key} job {j_idx}")
            require(is_strict_num(st_ms) and is_strict_num(fin_ms) and 0.0 <= st_ms <= fin_ms,
                    f"suite6 py_async invalid timestamps on {key} job {j_idx}")
            dur_ms = fin_ms - st_ms
            min_dur = 18.0 if slow_flag else 0.7
            require(dur_ms >= min_dur, f"suite6 py_async event duration {dur_ms:.3f} < {min_dur} on {key} job {j_idx}")
            require(isinstance(xl, list) and len(xl) == 6, f"suite6 py_async x dim mismatch on {key} job {j_idx}")
            for v in xl:
                require(is_strict_num(v) and -1e-12 <= float(v) <= 1.0 + 1e-12,
                        f"suite6 py_async x out of bounds on {key} job {j_idx}")
            recomp = eval_hartmann6(xl)
            require(is_strict_num(sc) and abs(float(sc) - recomp) <= 1e-10 * max(1.0, abs(recomp)),
                    f"suite6 py_async event score mismatch on {key} job {j_idx}")
            win_busy += max(0.0, min(fin_ms, T_ms) - min(st_ms, T_ms))
            if fin_ms <= T_ms:
                adm_events.append(ev)
        require(is_strict_int(r["done_le_T"]) and r["done_le_T"] == len(adm_events) and len(adm_events) >= 1,
                f"suite6 py_async done_le_T mismatch on {key}: reported {r['done_le_T']} != recomputed {len(adm_events)}")
        best_ev = min(adm_events, key=lambda e: e[4])
        require(is_strict_num(r["admissible_best_score"]) and abs(float(r["admissible_best_score"]) - best_ev[4]) <= 1e-12,
                f"suite6 py_async admissible_best_score mismatch on {key}")
        require(r["admissible_best_x"] == best_ev[5], f"suite6 py_async admissible_best_x mismatch on {key}")
        exp_util = round(min(1.0, win_busy / (4.0 * T_ms)), 4)
        require(is_strict_num(r["window_util"]) and abs(float(r["window_util"]) - exp_util) <= 1e-3,
                f"suite6 py_async window_util mismatch on {key}: reported {r['window_util']} != recomputed {exp_util}")
    require(seen_a == exp_a_keys, "suite6 py_async missing expected keys")


# ============================================================================
# Markdown Renderer (deterministic, checked byte-for-byte with --check-md)
# ============================================================================

def _med(vals: Sequence[float]) -> float:
    return float(statistics.median(vals))


def render_markdown(data: Dict[str, Any]) -> str:
    prov = data["provenance"]
    vers = prov["versions"]
    lines: List[str] = [
        "# Libga V8.1 Qualification Report — Lightweight Python Bindings (`nanobind`) & External Benchmark vs SciPy / Optuna / OR-Tools",
        "",
        "## 1. Provenance & Methodology",
        "",
        f"- **Schema**: `{data['schema_version']}`",
        f"- **C++ Core Headers SHA-256 (`include/`)**: `{prov['headers_digest'][:16]}...` (zero changes to the C++17 header-only core vs V8.0b `afae11b`)",
        f"- **Python Bindings & Packaging SHA-256 (`pyproject.toml` + `python/`)**: `{prov['python_bindings_digest'][:16]}...`",
        f"- **Compiled Extension Binary SHA-256 (`_libga`)**: `{prov['extension_sha256'][:16]}...`",
        f"- **Toolchain / Platform**: `{prov['compiler']}` on `{prov['platform']}`",
        f"- **Exact Package Versions**: `libga {vers['libga']}`, `Python {vers['python']}`, `nanobind {vers['nanobind']}`, `numpy {vers['numpy']}`, `scipy {vers['scipy']}`, `optuna {vers['optuna']}`, `ortools {vers['ortools']}`, `torch {vers['torch']}`",
        "- **Fairness & Verification Contract**:",
        "  - Every continuous, constrained, and multi-objective solver is wrapped by an independent Python call counter (`wrapper_evals`) enforcing an exact evaluation cap. In Suite 3 (constrained), both physical evaluations (`wrapper_evals`) and unique coordinates (`unique_evals`) are recorded; SciPy's `NonlinearConstraint` shares an exact `(f(x), g(x))` coordinate cache so objective and constraint queries on the same `x` are never double-counted.",
        "  - Optuna `GPSampler` runs with `torch` + `greenlet` enabled; Optuna `TPESampler` uses `multivariate=True`; SciPy `dual_annealing` keeps default local search within the exact evaluation cap.",
        "  - OR-Tools Routing (Suite 5) uses **native C++ `RegisterTransitMatrix` / `RegisterUnaryTransitVector`** (zero Python callbacks during Guided Local Search) with **5 repeated timed runs per cell**, compared separately against 1-island `libga_tsp` and 3-island `libga_tsp_3isl`.",
        "  - Every returned witness (`best_x`, `best_g`, Pareto front `(X, F)`, TSP tour, VRPTW routes, and Suite 6c per-job event traces) is independently re-evaluated and validated against canonical manifests in pure Python by `benchmarks/v8_1/report.py --check` (zero external dependencies, `-O`-safe).",
        "",
        "---",
        "",
        "## 2. Suite 1 — Expensive Continuous Optimization (100 Evaluations, 10 Seeds)",
        "",
        "Compares `libga` surrogate engines against Optuna `GPSampler` (PyTorch GP), Optuna `TPESampler` (multivariate), and SciPy `differential_evolution` at equal evaluation count (`100`) and reports total wall-clock solver runtime.",
        "",
        "| Benchmark | Solver | Med Best Score | IQR | Med Wall Time (ms) | Evals |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for pname in ("hartmann6", "ackley10", "rosenbrock10"):
        for sname in ("libga_bo", "libga_sa_sepcma", "libga_sa_lshade", "optuna_gp", "optuna_tpe", "scipy_de"):
            sub = [r for r in data["suite1_expensive_100"] if r["problem"] == pname and r["solver"] == sname]
            sc = sorted(r["best_score"] for r in sub)
            iqr = sc[7] - sc[2]
            lines.append(
                f"| `{pname}` | `{sname}` | {_med(sc):.4f} | {iqr:.4f} | {_med([r['elapsed_ms'] for r in sub]):.1f} | 100 |"
            )

    lines += [
        "",
        "---",
        "",
        "## 3. Suite 2 — Derivative-Free Continuous Optimization (2,000 Evaluations, 10 Seeds)",
        "",
        "Compares `libga.LShade` and `libga.SepCmaEs` (via Python callback) against SciPy `differential_evolution`, SciPy `dual_annealing`, and Optuna `CmaEsSampler`.",
        "",
        "| Benchmark | Solver | Med Best Score | IQR | Med Evals | Med Wall Time (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for pname in ("ackley10", "rosenbrock10", "rastrigin10"):
        for sname in ("libga_lshade", "libga_sepcma", "scipy_de", "scipy_da", "optuna_cmaes"):
            sub = [r for r in data["suite2_dfree_2000"] if r["problem"] == pname and r["solver"] == sname]
            sc = sorted(r["best_score"] for r in sub)
            iqr = sc[7] - sc[2]
            lines.append(
                f"| `{pname}` | `{sname}` | {_med(sc):.4f} | {iqr:.4f} | {int(_med([r['wrapper_evals'] for r in sub]))} | {_med([r['elapsed_ms'] for r in sub]):.1f} |"
            )

    lines += [
        "",
        "---",
        "",
        "## 4. Suite 3 — Constrained Engineering Optimization (150 Evaluations, 10 Seeds)",
        "",
        "Compares `libga.ConstrainedBayesOpt` and `libga.ConstrainedLShade` against Optuna constrained `TPESampler` and SciPy `differential_evolution(NonlinearConstraint)`. Med Feasible Score is computed strictly over feasible seeds (`-` if 0 feasible).",
        "",
        "| Benchmark | Solver | Feasible Seeds | Med Feasible Score | Med Phys / Uniq Evals | Med Wall Time (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for pname in ("spring", "vessel", "beam", "g08"):
        for sname in ("libga_cbo", "libga_clshade", "optuna_tpe_cons", "scipy_de_cons"):
            sub = [r for r in data["suite3_constrained_150"] if r["problem"] == pname and r["solver"] == sname]
            feas = [r["best_score"] for r in sub if r["feasible"]]
            f_str = f"{_med(feas):.4f}" if feas else "-"
            mp = int(_med([r["wrapper_evals"] for r in sub]))
            mu = int(_med([r["unique_evals"] for r in sub]))
            lines.append(
                f"| `{pname}` | `{sname}` | {len(feas)}/{len(sub)} | {f_str} | {mp} / {mu} | {_med([r['elapsed_ms'] for r in sub]):.1f} |"
            )

    lines += [
        "",
        "---",
        "",
        "## 5. Suite 4 — Multi-Objective Optimization (150 Evaluations, 10 Seeds)",
        "",
        "Compares all-evaluated 2D Hypervolume (`ref = [1.1, 1.1]` for `zdt1_6d`, `[2.5, 2.5]` for `dtlz2_6d`) across `libga.SurrogateMoeaD`, `libga.MoeaD`, and Optuna `NSGAIISampler`.",
        "",
        "| Benchmark | Solver | Med All-Eval HV | Med Pareto Size | Med Wall Time (ms) |",
        "|---|---|---:|---:|---:|",
    ]
    for pname in ("zdt1_6d", "dtlz2_6d"):
        for sname in ("libga_sa_moead", "libga_moead", "optuna_nsgaii"):
            sub = [r for r in data["suite4_multiobj_150"] if r["problem"] == pname and r["solver"] == sname]
            lines.append(
                f"| `{pname}` | `{sname}` | {_med([r['all_eval_hv'] for r in sub]):.4f} | {_med([r['pareto_count'] for r in sub]):.1f} | {_med([r['elapsed_ms'] for r in sub]):.1f} |"
            )

    lines += [
        "",
        "---",
        "",
        "## 6. Suite 5 — Combinatorial Routing (`TSP` & `VRPTW`) vs Native-Matrix OR-Tools (5 Runs Each)",
        "",
        "Pure-C++ GIL-released `libga.TspSolver` (5 seeds, 1-island and 3-island reported separately) and `libga.VrpTwSolver` (5 seeds) vs OR-Tools Routing using native C++ `RegisterTransitMatrix` + `RegisterUnaryTransitVector` (`PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH`, 5 timed repetitions per cell) on exact datasets from `benchmarks/data/`.",
        "",
        "### 6a. Euclidean TSP (`EUC_2D` exact integer on TSPLIB; float64 on `final-uniform-300`)",
        "",
        "| Instance | Budget (s) | `libga_tsp` (1-isl) Med | `libga_tsp_3isl` Med | `ortools_gls` Med (5 runs) | 1-isl vs OR-Tools | 3-isl vs OR-Tools |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for inst, _, _ in TSP_INSTANCES:
        for sec in TSP_BUDGETS_S:
            r1 = [r["tour_length"] for r in data["suite5_tsp"] if r["instance"] == inst and r["budget_s"] == sec and r["solver"] == "libga_tsp"]
            r3 = [r["tour_length"] for r in data["suite5_tsp"] if r["instance"] == inst and r["budget_s"] == sec and r["solver"] == "libga_tsp_3isl"]
            ro = [r["tour_length"] for r in data["suite5_tsp"] if r["instance"] == inst and r["budget_s"] == sec and r["solver"] == "ortools_gls"]
            m1, m3, mo = _med(r1), _med(r3), _med(ro)
            g1 = (m1 - mo) / mo * 100.0
            g3 = (m3 - mo) / mo * 100.0
            lines.append(f"| `{inst}` | {sec:.2f} | {m1:.2f} | {m3:.2f} | {mo:.2f} | {g1:+.2f}% | {g3:+.2f}% |")

    lines += [
        "",
        "### 6b. Solomon VRPTW (Exact Float64 Capacity & Time-Window Validation, 5 Runs Each)",
        "",
        "Note: OR-Tools scales distances/times by `10,000` with `ceil` on travel+service times to guarantee strict float64 feasibility.",
        "",
        "| Instance | Budget (s) | `libga_vrptw` Feas | `libga_vrptw` Med Dist (Routes) | `ortools_vrptw` Feas | `ortools_vrptw` Med Dist (Routes) | `libga` vs OR-Tools |",
        "|---|---:|:---:|---:|:---:|---:|---:|",
    ]
    for inst, _ in VRPTW_INSTANCES:
        for sec in VRPTW_BUDGETS_S:
            lg = [r for r in data["suite5_vrptw"] if r["instance"] == inst and r["budget_s"] == sec and r["solver"] == "libga_vrptw"]
            ot = [r for r in data["suite5_vrptw"] if r["instance"] == inst and r["budget_s"] == sec and r["solver"] == "ortools_vrptw"]
            lg_f = [r for r in lg if r["feasible"]]
            ot_f = [r for r in ot if r["feasible"]]
            lg_d = _med([r["distance"] for r in lg_f]) if lg_f else float("nan")
            lg_r = _med([r["num_routes"] for r in lg_f]) if lg_f else 0.0
            ot_d = _med([r["distance"] for r in ot_f]) if ot_f else float("nan")
            ot_r = _med([r["num_routes"] for r in ot_f]) if ot_f else 0.0
            gap_s = f"{(lg_d - ot_d) / ot_d * 100.0:+.2f}%" if (lg_f and ot_f) else "-"
            lines.append(
                f"| `{inst}` | {sec:.2f} | {len(lg_f)}/{len(lg)} | {lg_d:.2f} ({lg_r:.0f}) | {len(ot_f)}/{len(ot)} | {ot_d:.2f} ({ot_r:.0f}) | {gap_s} |"
            )

    # Suite 6
    s6 = data["suite6_binding_runtime"]
    p_ls = s6["cpp_vs_py_parity"]["lshade_ackley10_2000"]
    p_bo = s6["cpp_vs_py_parity"]["bayesopt_hartmann6_100"]
    gil = s6["gil_release_tsp_4x_a280_fixed_work"]
    sync_a = [r for r in s6["py_async_bimodal"] if r["mode"] == "sync_pool"]
    async_a = [r for r in s6["py_async_bimodal"] if r["mode"] == "async_tokens"]
    sync_done = _med([r["done_le_T"] for r in sync_a])
    async_done = _med([r["done_le_T"] for r in async_a])
    lines += [
        "",
        "---",
        "",
        "## 7. Suite 6 — C++ vs Python Parity, Equal-Work GIL Speedup & Event-Traced Async Python",
        "",
        "### 7a. C++ Native vs Python Bindings Trajectory Parity & End-to-End Delta (Same Seed & Budget)",
        "",
        "Note: the timing delta reflects end-to-end pure-Python objective + nanobind callback marshaling vs compiled C++ objective + engine (not isolated marshaling alone).",
        "",
        "| Workload | C++ Best Score | Python Best Score | Abs Diff | C++ Time (ms) | Python Time (ms) | End-to-End Delta (µs/eval) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `LShade` (`ackley10`, 2000 evals, s8601) | {p_ls['cpp_score']:.12f} | {p_ls['py_score']:.12f} | {p_ls['abs_diff']:.2e} | {p_ls['cpp_ms']:.2f} | {p_ls['py_ms']:.2f} | {p_ls['delta_us_per_eval']:.2f} |",
        f"| `BayesOpt` (`hartmann6`, 100 evals, s8601) | {p_bo['cpp_score']:.12f} | {p_bo['py_score']:.12f} | {p_bo['abs_diff']:.2e} | {p_bo['cpp_ms']:.2f} | {p_bo['py_ms']:.2f} | {p_bo['delta_us_per_eval']:.2f} |",
        "",
        "### 7b. Equal-Work GIL Release Computational Scaling (4 × `TspSolver(a280, Budget(10,000,000))`)",
        "",
        f"- **4 Sequential Fixed-Work Solvers**: `{gil['seq_4x_ms']:.1f} ms` (scores: `{gil['seq_scores']}`)",
        f"- **4 Python Threads (GIL released, identical fixed work & scores)**: `{gil['par_4x_ms']:.1f} ms` -> **`{gil['wallclock_speedup']:.2f}x` equal-work speedup**",
        "",
        "### 7c. Event-Traced Python `ThreadPoolExecutor` Sync vs Async Token `BatchBayesOpt` (PRNG 25% Slow 1 ms / 20 ms, `q=4`, 120 ms, 5 Seeds)",
        "",
        "Uses identical worker-recorded admissibility (`worker_finish_ms <= 120 ms`), windowed `[0, 120 ms]` utilization, and deterministic per-seed PRNG 25% slow Bernoulli delays (`SplitMix64(seed, job_idx)`).",
        "",
        "| Mode | Med Done <= T | Med Admissible Best Score | Med [0,T] Window Util | Throughput vs Sync |",
        "|---|---:|---:|---:|---:|",
        f"| `sync_pool` (`ask` + `tell_batch`) | {sync_done:.1f} | {_med([r['admissible_best_score'] for r in sync_a]):.4f} | {_med([r['window_util'] for r in sync_a])*100.0:.1f}% | - |",
        f"| `async_tokens` (`ask_async` + `try_tell`) | {async_done:.1f} | {_med([r['admissible_best_score'] for r in async_a]):.4f} | {_med([r['window_util'] for r in async_a])*100.0:.1f}% | **{async_done / max(1e-9, sync_done):.2f}x** |",
        "",
        "---",
        "",
        "## 8. Scope & Limitations",
        "",
        "- **Opt-in packaging**: `pyproject.toml` + `python/CMakeLists.txt` build the `_libga` nanobind extension without modifying the pure header-only C++17 `CMakeLists.txt` or `include/` headers.",
        "- **Safety & lifecycle contracts**: all callback and returned NumPy arrays are freshly owned (`nb::capsule`); non-native-endian and unaligned byte-strided inputs are normalized safely; `bool`, `complex`, and unsigned overflows are rejected strictly; `ProposalToken` is immutable and hashable; per-instance & per-`Budget` fail-fast exclusivity guards prevent reentrant/concurrent corruption or worker self-shutdown; cyclic GC `tp_traverse`/`tp_clear` collects callback reference cycles cleanly; timed combinatorial runs check Python signals cooperatively every ~50 ms (fixed-work runs execute atomically for bit-exact determinism).",
        "- **Benchmark scope**: all external benchmark numbers reflect this exact platform and package versions; on fast pure-Python objectives, Python callback execution adds measurable overhead compared to native C++ or vectorized SciPy internals.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Libga V8.1 Python bindings benchmark & verifier")
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--run", action="store_true", help="Run full benchmark and regenerate results.json + REPORT-V8-1.md")
    ap.add_argument("--check", action="store_true", help="Verify results.json independently (pure stdlib, -O-safe)")
    ap.add_argument("--check-md", action="store_true", help="Verify docs/REPORT-V8-1.md matches rendered results.json")
    args = ap.parse_args()

    repo = args.repo.resolve()
    res_path = repo / "benchmarks/v8_1/results.json"
    md_path = repo / "docs/REPORT-V8-1.md"

    if args.run:
        data = _run_all_suites(repo)
        verify_results(data, repo)
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        md_text = render_markdown(data)
        md_path.write_text(md_text)
        print(f"OK: wrote {res_path} and {md_path} (all checks passed).")
        return

    if args.check or args.check_md:
        require(res_path.is_file(), f"missing {res_path}")
        data = json.loads(res_path.read_text())
        verify_results(data, repo)
        if args.check_md:
            require(md_path.is_file(), f"missing {md_path}")
            expected_md = render_markdown(data)
            actual_md = md_path.read_text()
            require(actual_md == expected_md, f"{md_path} out of sync with {res_path}")
        print("OK: V8.1 results.json and REPORT-V8-1.md verified.")
        return

    ap.error("specify --run or --check [--check-md]")


if __name__ == "__main__":
    main()
