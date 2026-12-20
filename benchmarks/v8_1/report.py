#!/usr/bin/env python3
"""Libga V8.1 Python Bindings Benchmark & Independent Integrity Verifier (schema v8_1_v4).

Modes:
  --run                   Build sdist -> wheel, install in a temporary directory and verify
                          the loaded `_libga` binary against live sources (R1-B03), execute all
                          6 V8.1 suites comparing libga Python bindings against SciPy, Optuna
                          (GPSampler/TPESampler/CmaEsSampler/NSGAIISampler), and OR-Tools Routing
                          (native C++ RegisterTransitMatrix TSP & VRPTW), plus full evaluation-sequence
                          C++ vs Python trajectory parity & warmed multi-rep overhead (R1-B04),
                          witness-verified equal-work 4-thread GIL scaling (R1-B02), and sweep-line
                          verified async Python ThreadPoolExecutor throughput (R1-B01).
                          Writes benchmarks/v8_1/results.json and docs/REPORT-V8-1.md.
  --check                 Pure-stdlib independent verification of results.json (safe under `python3 -O`;
                          requires NO external packages such as numpy/scipy/optuna/ortools/libga).
  --check-md              Additionally verifies docs/REPORT-V8-1.md is byte-identical to the
                          Markdown rendered from results.json.
  --verify-installed-ext  Optional extra check (with --check) authenticating the currently installed
                          `libga._libga` binary on disk against `results.json` provenance.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "v8_1_v4"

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

PARITY_WARMUP_REPS = 3
PARITY_TIMED_REPS = 15
GIL_SEEDS = (8610, 8611, 8612, 8613)
GIL_WORK_PER_SOLVER = 10000000
ASYNC_MAX_WORKERS = 4
ASYNC_SEEDS = (8621, 8622, 8623, 8624, 8625)
ASYNC_BUDGET_MS = 120.0

_HEX_CHARS = frozenset("0123456789abcdef")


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


def is_sha256_hex(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in _HEX_CHARS for c in v)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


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


def compute_source_tree_digest(headers_digest: str, bindings_digest: str) -> str:
    return sha256_bytes(f"{headers_digest}:{bindings_digest}".encode("ascii"))


def expected_source_stamp(headers_digest: str, bindings_digest: str, source_tree_digest: str) -> str:
    return f"LIBGA_V8_1_SOURCE_STAMP:{headers_digest}:{bindings_digest}:{source_tree_digest}"


def compute_gil_run_fingerprint(seed: int, work_consumed: int, stats: Dict[str, int], best_tour: Sequence[int]) -> str:
    payload = json.dumps(
        [
            seed,
            work_consumed,
            [
                stats["children"],
                stats["accepted"],
                stats["duplicates"],
                stats["renewals"],
                stats["improvements"],
                stats["migrations"],
            ],
            list(best_tour),
        ],
        separators=(",", ":"),
    ).encode("ascii")
    return sha256_bytes(payload)


def compute_eval_trace_sha256(eval_trace: Sequence[Sequence[Any]], use_cpp: bool = False) -> str:
    """Canonical SHA-256 over an ordered continuous evaluation sequence [(x_list, y), ...]."""
    h = hashlib.sha256()
    y_idx = 2 if use_cpp else 1
    for step_k, row in enumerate(eval_trace):
        xs = [f"{float(v):.17g}" for v in row[3 if use_cpp else 0]]
        yv = f"{float(row[y_idx]):.17g}"
        h.update(f"{step_k}:{','.join(xs)}->{yv}\n".encode("ascii"))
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
            d = math.hypot(nodes[prev][0] - nodes[u][0], nodes[prev][1] - nodes[0 + u][1])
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
# Hermetic Build-Chain Provenance Helper (R1-B03: sources -> sdist -> wheel -> _libga)
# ============================================================================

def _build_and_install_provenance_wheel(repo: Path, target: Path) -> Dict[str, Any]:
    """Builds clean sdist -> wheel from `repo`, inspects embedded .rodata stamp inside the wheel's
    compiled extension BEFORE installation, and installs the exact produced wheel in a temporary directory BEFORE `libga` is imported (guaranteeing 1-to-1 source -> wheel -> binary provenance)."""
    require("libga" not in sys.modules and "libga._libga" not in sys.modules,
            "libga must NOT be imported prior to hermetic sdist->wheel build & installation")
    exp_hdr = compute_headers_digest(repo)
    exp_py = compute_python_bindings_digest(repo)
    exp_tree = compute_source_tree_digest(exp_hdr, exp_py)
    exp_stamp = expected_source_stamp(exp_hdr, exp_py, exp_tree)

    with tempfile.TemporaryDirectory(prefix="libga-v81-build-") as td_raw:
        td = Path(td_raw)
        dist_dir = td / "dist"
        sdist_dir = td / "sdist"
        wheel_dir = td / "wheel"
        dist_dir.mkdir()
        sdist_dir.mkdir()
        wheel_dir.mkdir()

        print("[V8.1] Building clean sdist -> wheel (-Werror) for cryptographic binary provenance...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(dist_dir), str(repo)],
            check=True,
        )
        tars = sorted(glob.glob(str(dist_dir / "libga-*.tar.gz")))
        require(len(tars) == 1, f"expected 1 sdist tarball, got {tars}")
        sdist_p = Path(tars[0])
        sdist_sha = sha256_file(sdist_p)
        with tarfile.open(sdist_p, "r:gz") as tf:
            for member in tf.getmembers():
                require(not member.issym() and not member.islnk(), f"unexpected link in sdist: {member.name}")
                out_p = (sdist_dir / member.name).resolve()
                require(str(out_p).startswith(str(sdist_dir.resolve()) + os.sep), f"unsafe sdist path: {member.name}")
            tf.extractall(sdist_dir)

        unpacked = sorted(p for p in sdist_dir.glob("libga-*") if p.is_dir())
        require(len(unpacked) == 1, f"expected 1 unpacked sdist dir, got {unpacked}")
        require(compute_headers_digest(unpacked[0]) == exp_hdr, "sdist headers_digest diverged from repo")
        require(compute_python_bindings_digest(unpacked[0]) == exp_py, "sdist python_bindings_digest diverged from repo")

        subprocess.run(
            [
                sys.executable, "-m", "build", "--wheel", "--no-isolation",
                "--config-setting=cmake.define.LIBGA_PYTHON_WERROR=ON",
                "--outdir", str(wheel_dir), str(unpacked[0]),
            ],
            check=True,
        )
        whls = sorted(glob.glob(str(wheel_dir / "libga-*.whl")))
        require(len(whls) == 1, f"expected 1 wheel, got {whls}")
        whl_p = Path(whls[0])
        whl_sha = sha256_file(whl_p)

        ext_members: List[Tuple[str, bytes]] = []
        with zipfile.ZipFile(whl_p, "r") as zf:
            for name in zf.namelist():
                if name.startswith("libga/_libga") and (
                    name.endswith(".so") or name.endswith(".pyd") or name.endswith(".dylib")
                ):
                    ext_members.append((name, zf.read(name)))
        require(len(ext_members) == 1, f"expected 1 _libga binary inside wheel, found {[m[0] for m in ext_members]}")
        whl_ext_member, whl_ext_bytes = ext_members[0]
        whl_ext_sha = sha256_bytes(whl_ext_bytes)
        require(exp_stamp.encode("ascii") in whl_ext_bytes,
                "built wheel extension is missing embedded LIBGA_V8_1_SOURCE_STAMP in .rodata")

        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(target), str(whl_p)],
            check=True,
        )
        sys.path.insert(0, str(target))
        importlib.invalidate_caches()
        return {
            "headers_digest": exp_hdr,
            "python_bindings_digest": exp_py,
            "source_tree_digest": exp_tree,
            "sdist_filename": sdist_p.name,
            "sdist_sha256": sdist_sha,
            "wheel_filename": whl_p.name,
            "wheel_sha256": whl_sha,
            "wheel_extension_member": whl_ext_member,
            "wheel_extension_sha256": whl_ext_sha,
            "expected_stamp": exp_stamp,
        }


# ============================================================================
# Suite Execution (--run mode, lazy imports AFTER hermetic wheel install)
# ============================================================================

class _EvalBudgetStop(Exception):
    pass


def _resolve_cxx_compiler() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        return env_cxx
    for cand in ("clang++", "g++", "c++"):
        found = shutil.which(cand)
        if found:
            return cand
    raise RuntimeError("No C++17 compiler found (set CXX environment variable)")


def _run_all_suites(repo: Path, target: Path) -> Dict[str, Any]:
    build_chain = _build_and_install_provenance_wheel(repo, target)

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
    ext_bytes = ext_path.read_bytes()
    require(ext_path.is_relative_to(target.resolve()), "extension loaded outside temporary installation")
    ext_sha256 = sha256_bytes(ext_bytes)
    bi = dict(libga.__build_info__)

    # Authenticate Link 3 -> Link 4 immediately at runtime before running a single benchmark!
    require(ext_sha256 == build_chain["wheel_extension_sha256"],
            f"loaded _libga SHA-256 ({ext_sha256}) != built wheel member SHA-256 ({build_chain['wheel_extension_sha256']})")
    require(ext_path.name == Path(build_chain["wheel_extension_member"]).name,
            "loaded _libga filename does not match wheel extension member")
    require(bi.get("headers_digest") == build_chain["headers_digest"],
            "loaded _libga embedded headers_digest mismatch vs live include/")
    require(bi.get("python_bindings_digest") == build_chain["python_bindings_digest"],
            "loaded _libga embedded python_bindings_digest mismatch vs live python/ + pyproject.toml")
    require(bi.get("source_tree_digest") == build_chain["source_tree_digest"],
            "loaded _libga embedded source_tree_digest mismatch")
    require(build_chain["expected_stamp"].encode("ascii") in ext_bytes,
            "loaded _libga binary on disk is missing embedded source stamp")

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
    # Suite 5: Combinatorial Routing (TSP & VRPTW) — libga vs Native-Matrix OR-Tools GLS
    # Records exact `overshoot_ms = max(0, solve_ms - budget_ms)` for cooperative budget audit (Sec. 4).
    # ------------------------------------------------------------------------
    print("[V8.1] Suite 5: Combinatorial Routing (TSP & VRPTW vs native-matrix OR-Tools GLS, 5 reps)...", flush=True)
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
            budget_ms = sec * 1000.0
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
                    s_ms = round((t_end - t_solve0) * 1000.0, 3)
                    e_ms = round(max(s_ms, (t_end - t0) * 1000.0), 3)
                    tsp_rows.append({
                        "instance": name,
                        "dataset": rel_path,
                        "integer_distances": int_dist,
                        "budget_s": sec,
                        "solver": sname,
                        "seed": seed,
                        "tour_length": float(length),
                        "solve_ms": s_ms,
                        "overshoot_ms": round(max(0.0, s_ms - budget_ms), 3),
                        "elapsed_ms": e_ms,
                        "tour": tour,
                    })

            for rep in TSP_ORTOOLS_REPS:
                t0 = time.perf_counter()
                mgr = pywrapcp.RoutingIndexManager(n, 1, 0)
                routing = pywrapcp.RoutingModel(mgr)
                cb_idx = routing.RegisterTransitMatrix(dmat)
                routing.SetArcCostEvaluatorOfAllVehicles(cb_idx)
                sp = pywrapcp.DefaultRoutingSearchParameters()
                sp.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
                sp.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
                sp.time_limit.FromMilliseconds(int(round(budget_ms)))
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
                s_ms = round((t_end - t_solve0) * 1000.0, 3)
                e_ms = round(max(s_ms, (t_end - t0) * 1000.0), 3)
                tsp_rows.append({
                    "instance": name,
                    "dataset": rel_path,
                    "integer_distances": int_dist,
                    "budget_s": sec,
                    "solver": "ortools_gls",
                    "seed": rep,
                    "tour_length": float(or_len),
                    "solve_ms": s_ms,
                    "overshoot_ms": round(max(0.0, s_ms - budget_ms), 3),
                    "elapsed_ms": e_ms,
                    "tour": or_tour,
                })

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
            budget_ms = sec * 1000.0
            for seed in VRPTW_LIBGA_SEEDS:
                t0 = time.perf_counter()
                solver = libga.VrpTwSolver(depot_np, custs_np, capacity=cap, seed=seed)
                t_solve0 = time.perf_counter()
                solver.run(libga.Budget.from_seconds(sec))
                t_end = time.perf_counter()
                sol = solver.decoded_solution()
                routes = [[int(u) for u in r] for r in sol["routes"]]
                dist_v, tw_v, feas_v = verify_vrptw_routes(cap, depot, custs, routes)
                s_ms = round((t_end - t_solve0) * 1000.0, 3)
                e_ms = round(max(s_ms, (t_end - t0) * 1000.0), 3)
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
                    "solve_ms": s_ms,
                    "overshoot_ms": round(max(0.0, s_ms - budget_ms), 3),
                    "elapsed_ms": e_ms,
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
                sp.time_limit.FromMilliseconds(int(round(budget_ms)))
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
                s_ms = round((t_end - t_solve0) * 1000.0, 3)
                e_ms = round(max(s_ms, (t_end - t0) * 1000.0), 3)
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
                    "solve_ms": s_ms,
                    "overshoot_ms": round(max(0.0, s_ms - budget_ms), 3),
                    "elapsed_ms": e_ms,
                    "routes": or_routes,
                })

    # ------------------------------------------------------------------------
    # Suite 6: Full Evaluation-Sequence Trajectory Parity + Warmed Multi-Rep Overhead (R1-B04 / Sec. 4),
    #          Witness-Verified Equal-Work GIL Speedup (R1-B02), and
    #          Sweep-Line Verified Async Python ThreadPoolExecutor (R1-B01)
    # ------------------------------------------------------------------------
    print("[V8.1] Suite 6: Full Trajectory Parity, Warmed Overhead, Equal-Work GIL & Sweep-Verified Async...", flush=True)
    cpp_parity_src = f"""
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

struct TracePoint {{
    std::vector<double> x;
    double y;
}};

struct Ackley10 {{
    mutable std::vector<TracePoint>* trace = nullptr;
    std::size_t size() const noexcept {{ return 10; }}
    double lower(std::size_t) const noexcept {{ return -5.0; }}
    double upper(std::size_t) const noexcept {{ return 5.0; }}
    double evaluate(ga::View<const double> x) const {{
#if defined(__clang__)
        // Bit-exact trajectory parity: forbid FMA contraction in the objective only (AppleClang arm64 defaults
        // to -ffp-contract=on), mirroring the unfused CPython `math` reference objective evaluated via the bindings.
#pragma clang fp contract(off)
#endif
        double s1 = 0.0, s2 = 0.0;
        constexpr double tp = 2.0 * 3.14159265358979323846;
        constexpr double e1 = 2.71828182845904523536;
        for (std::size_t i = 0; i < 10; ++i) {{ s1 += x[i] * x[i]; s2 += std::cos(tp * x[i]); }}
        const double y = -20.0 * std::exp(-0.2 * std::sqrt(s1 / 10.0)) - std::exp(s2 / 10.0) + 20.0 + e1;
        if (trace) trace->push_back({{std::vector<double>(x.data, x.data + 10), y}});
        return y;
    }}
}};

struct Hartmann6 {{
    mutable std::vector<TracePoint>* trace = nullptr;
    std::size_t size() const noexcept {{ return 6; }}
    double lower(std::size_t) const noexcept {{ return 0.0; }}
    double upper(std::size_t) const noexcept {{ return 1.0; }}
    double evaluate(ga::View<const double> x) const {{
#if defined(__clang__)
        // Bit-exact trajectory parity: forbid FMA contraction in the objective only (AppleClang arm64 defaults
        // to -ffp-contract=on), mirroring the unfused CPython `math` reference objective evaluated via the bindings.
#pragma clang fp contract(off)
#endif
        static constexpr double alpha[4] = {{1.0, 1.2, 3.0, 3.2}};
        static constexpr double A[4][6] = {{
            {{10.0, 3.0, 17.0, 3.5, 1.7, 8.0}},
            {{0.05, 10.0, 17.0, 0.1, 8.0, 14.0}},
            {{3.0, 3.5, 1.7, 10.0, 17.0, 8.0}},
            {{17.0, 8.0, 0.05, 10.0, 0.1, 14.0}},
        }};
        static constexpr double P[4][6] = {{
            {{0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886}},
            {{0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991}},
            {{0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650}},
            {{0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381}},
        }};
        double tot = 0.0;
        for (int i = 0; i < 4; ++i) {{
            double s = 0.0;
            for (int j = 0; j < 6; ++j) {{ const double d = x[j] - P[i][j]; s += A[i][j] * d * d; }}
            tot -= alpha[i] * std::exp(-s);
        }}
        if (trace) trace->push_back({{std::vector<double>(x.data, x.data + 6), tot}});
        return tot;
    }}
}};

static void print_trace(const std::vector<TracePoint>& tr) {{
    std::cout << "[";
    for (std::size_t k = 0; k < tr.size(); ++k) {{
        if (k) std::cout << ",";
        std::cout << "[[";
        for (std::size_t d = 0; d < tr[k].x.size(); ++d) {{
            if (d) std::cout << ",";
            std::cout << tr[k].x[d];
        }}
        std::cout << "]," << tr[k].y << "]";
    }}
    std::cout << "]";
}}

static void print_vec(const std::vector<double>& v) {{
    std::cout << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {{
        if (i) std::cout << ",";
        std::cout << v[i];
    }}
    std::cout << "]";
}}

int main() {{
    constexpr int kWarmup = {PARITY_WARMUP_REPS};
    constexpr int kReps = {PARITY_TIMED_REPS};

    // 1. Untimed full-sequence trajectory capture
    std::vector<TracePoint> ls_trace, bo_trace;
    ls_trace.reserve(2000);
    bo_trace.reserve(100);
    double ls_ref = 0.0, bo_ref = 0.0;
    {{
        Ackley10 a10{{&ls_trace}};
        ga::real::LShade<const Ackley10> ls(a10, 8601);
        ga::Budget b(2000);
        ls.run(b);
        ls_ref = ls.best_score();
    }}
    {{
        Hartmann6 h6{{&bo_trace}};
        ga::surrogate::BayesOpt<const Hartmann6> bo(h6, 8601);
        ga::Budget b(100);
        bo.run(b);
        bo_ref = bo.best_score();
    }}

    // 2. Uninstrumented warmed multi-repetition timing (eliminates cold page-fault / Turbo bias)
    Ackley10 a10_fast{{nullptr}};
    for (int w = 0; w < kWarmup; ++w) {{
        ga::real::LShade<const Ackley10> ls(a10_fast, 8601);
        ga::Budget b(2000);
        ls.run(b);
        if (ls.best_score() != ls_ref) std::abort();
    }}
    std::vector<double> ls_reps;
    ls_reps.reserve(kReps);
    for (int r = 0; r < kReps; ++r) {{
        auto t0 = std::chrono::steady_clock::now();
        ga::real::LShade<const Ackley10> ls(a10_fast, 8601);
        ga::Budget b(2000);
        ls.run(b);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ls.best_score() != ls_ref) std::abort();
        ls_reps.push_back(ms);
    }}

    Hartmann6 h6_fast{{nullptr}};
    for (int w = 0; w < kWarmup; ++w) {{
        ga::surrogate::BayesOpt<const Hartmann6> bo(h6_fast, 8601);
        ga::Budget b(100);
        bo.run(b);
        if (bo.best_score() != bo_ref) std::abort();
    }}
    std::vector<double> bo_reps;
    bo_reps.reserve(kReps);
    for (int r = 0; r < kReps; ++r) {{
        auto t0 = std::chrono::steady_clock::now();
        ga::surrogate::BayesOpt<const Hartmann6> bo(h6_fast, 8601);
        ga::Budget b(100);
        bo.run(b);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (bo.best_score() != bo_ref) std::abort();
        bo_reps.push_back(ms);
    }}

    std::cout << std::setprecision(17)
              << "{{\\"lshade_score\\":" << ls_ref << ",\\"lshade_reps\\":";
    print_vec(ls_reps);
    std::cout << ",\\"lshade_trace\\":";
    print_trace(ls_trace);
    std::cout << ",\\"bo_score\\":" << bo_ref << ",\\"bo_reps\\":";
    print_vec(bo_reps);
    std::cout << ",\\"bo_trace\\":";
    print_trace(bo_trace);
    std::cout << "}}\\n";
    return 0;
}}
"""
    cxx = _resolve_cxx_compiler()
    with tempfile.TemporaryDirectory(prefix="libga-v81-cpp-") as td:
        src_p = Path(td) / "parity.cpp"
        bin_p = Path(td) / "parity"
        src_p.write_text(cpp_parity_src)
        subprocess.run(
            [cxx, "-std=c++17", "-O3", f"-I{repo / 'include'}", str(src_p), "-o", str(bin_p)],
            check=True,
        )
        cpp_out = json.loads(subprocess.check_output([str(bin_p)], text=True))

    def _run_py_parity_and_timing(
        cls: Any,
        fn: Callable[[Sequence[float]], float],
        lo_np: Any,
        hi_np: Any,
        n_evals: int,
        cpp_score: float,
        cpp_trace: List[List[Any]],
        cpp_reps_raw: List[float],
    ) -> Dict[str, Any]:
        # 1. Untimed full evaluation-sequence capture in Python
        py_trace_raw: List[Tuple[List[float], float]] = []

        def _traced_obj(x_arr: Any) -> float:
            xl = [float(v) for v in x_arr]
            yv = fn(xl)
            py_trace_raw.append((xl, yv))
            return yv

        opt_tr = cls(_traced_obj, lo_np, hi_np, seed=8601)
        opt_tr.run(libga.Budget(n_evals))
        py_score = float(opt_tr.best_score)
        py_best_x = [float(v) for v in opt_tr.best.tolist()]
        require(len(py_trace_raw) == n_evals and len(cpp_trace) == n_evals, "trajectory length mismatch")

        eval_trace: List[List[Any]] = []
        max_dx = 0.0
        max_dy = 0.0
        matched_steps = 0
        for k in range(n_evals):
            px, py_y = py_trace_raw[k]
            cx, cpp_y = cpp_trace[k][0], float(cpp_trace[k][1])
            step_dx = max(abs(float(a) - float(b)) for a, b in zip(px, cx))
            step_dy = abs(py_y - cpp_y)
            if step_dx > max_dx:
                max_dx = step_dx
            if step_dy > max_dy:
                max_dy = step_dy
            if step_dx <= 1e-12 and step_dy <= 1e-12:
                matched_steps += 1
            eval_trace.append([px, py_y, cpp_y, cx])
        require(matched_steps == n_evals, f"C++ vs Python trajectory diverged: matched {matched_steps}/{n_evals}")

        # 2. Uninstrumented warmed multi-repetition timing in Python
        for _ in range(PARITY_WARMUP_REPS):
            ow = cls(fn, lo_np, hi_np, seed=8601)
            ow.run(libga.Budget(n_evals))
            require(float(ow.best_score) == py_score, "Python warmup determinism drift")

        py_reps: List[float] = []
        for _ in range(PARITY_TIMED_REPS):
            t0_r = time.perf_counter()
            ot = cls(fn, lo_np, hi_np, seed=8601)
            ot.run(libga.Budget(n_evals))
            ms_r = round(max(1e-4, (time.perf_counter() - t0_r) * 1000.0), 4)
            require(float(ot.best_score) == py_score, "Python timed rep determinism drift")
            py_reps.append(ms_r)

        cpp_reps = [round(max(1e-4, float(v)), 4) for v in cpp_reps_raw]
        s_cpp = sorted(cpp_reps)
        s_py = sorted(py_reps)
        cpp_med = round(float(statistics.median(s_cpp)), 3)
        py_med = round(float(statistics.median(s_py)), 3)
        cpp_iqr = round(s_cpp[11] - s_cpp[3], 3)
        py_iqr = round(s_py[11] - s_py[3], 3)

        return {
            "seed": 8601,
            "evals": n_evals,
            "warmup_reps": PARITY_WARMUP_REPS,
            "timed_reps": PARITY_TIMED_REPS,
            "cpp_score": float(cpp_score),
            "py_score": py_score,
            "abs_diff": abs(float(cpp_score) - py_score),
            "py_best_x": py_best_x,
            "matched_trajectory_steps": matched_steps,
            "max_coord_abs_diff": float(max_dx),
            "max_eval_score_abs_diff": float(max_dy),
            "py_trajectory_sha256": compute_eval_trace_sha256(eval_trace, use_cpp=False),
            "cpp_trajectory_sha256": compute_eval_trace_sha256(eval_trace, use_cpp=True),
            "cpp_reps_ms": cpp_reps,
            "py_reps_ms": py_reps,
            "cpp_ms": cpp_med,
            "cpp_iqr_ms": cpp_iqr,
            "py_ms": py_med,
            "py_iqr_ms": py_iqr,
            "delta_us_per_eval": round((py_med - cpp_med) * 1000.0 / float(n_evals), 3),
            "eval_trace": eval_trace,
        }

    parity_ls = _run_py_parity_and_timing(
        libga.LShade,
        eval_ackley10,
        np.full(10, -5.0),
        np.full(10, 5.0),
        2000,
        float(cpp_out["lshade_score"]),
        cpp_out["lshade_trace"],
        cpp_out["lshade_reps"],
    )
    parity_bo = _run_py_parity_and_timing(
        libga.BayesOpt,
        eval_hartmann6,
        np.zeros(6),
        np.ones(6),
        100,
        float(cpp_out["bo_score"]),
        cpp_out["bo_trace"],
        cpp_out["bo_reps"],
    )

    # 6b. Witness-verified Equal-WORK GIL release computational scaling (R1-B02):
    # Records Budget.work, Engine Stats, full 280-city best_tour, independently recomputed score,
    # and deterministic SHA-256 final-state fingerprint for ALL 8 runs (4 sequential + 4 parallel threads).
    a280_list = load_tsp_file(repo / "benchmarks/data/a280.txt")
    a280_pts = np.array(a280_list, dtype=np.float64)

    def _run_one_gil_tsp(sd: int) -> Dict[str, Any]:
        s = libga.TspSolver(a280_pts, integer_distances=True, seed=sd)
        b = libga.Budget(GIL_WORK_PER_SOLVER)
        s.run(b)
        tour = [int(v) for v in s.best.tolist()]
        rep_sc = float(s.best_score)
        ver_sc = verify_tsp_tour(a280_list, tour, True)
        require(rep_sc == ver_sc, f"GIL TSP score mismatch on seed {sd}: {rep_sc} != {ver_sc}")
        st = s.stats
        st_dict = {
            "children": int(st.children),
            "accepted": int(st.accepted),
            "duplicates": int(st.duplicates),
            "renewals": int(st.renewals),
            "improvements": int(st.improvements),
            "migrations": int(st.migrations),
        }
        w_used = int(b.work)
        fp = compute_gil_run_fingerprint(sd, w_used, st_dict, tour)
        return {
            "seed": sd,
            "work_limit": GIL_WORK_PER_SOLVER,
            "work_consumed": w_used,
            "stats": st_dict,
            "reported_score": rep_sc,
            "verified_score": ver_sc,
            "run_fingerprint_sha256": fp,
            "best_tour": tour,
        }

    t0 = time.perf_counter()
    seq_runs = [_run_one_gil_tsp(sd) for sd in GIL_SEEDS]
    gil_seq_ms = (time.perf_counter() - t0) * 1000.0

    par_runs_opt: List[Optional[Dict[str, Any]]] = [None] * len(GIL_SEEDS)
    par_errs: List[BaseException] = []

    def _gil_worker(idx: int, sd: int) -> None:
        try:
            par_runs_opt[idx] = _run_one_gil_tsp(sd)
        except BaseException as exc:  # pragma: no cover
            par_errs.append(exc)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=_gil_worker, args=(k, sd)) for k, sd in enumerate(GIL_SEEDS)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    gil_par_ms = (time.perf_counter() - t0) * 1000.0
    if par_errs:
        raise par_errs[0]
    par_runs = [r for r in par_runs_opt if r is not None]
    require(len(par_runs) == len(GIL_SEEDS), "incomplete parallel GIL runs")
    for k in range(len(GIL_SEEDS)):
        require(seq_runs[k]["run_fingerprint_sha256"] == par_runs[k]["run_fingerprint_sha256"],
                f"GIL fixed-work final-state drift on slot {k}")

    seq_scores = [r["verified_score"] for r in seq_runs]
    par_scores = [r["verified_score"] for r in par_runs]
    logical_cpus = max(1, int(os.cpu_count() or 1))
    hw_ceiling = min(len(GIL_SEEDS), logical_cpus)
    gil_seq_round = round(gil_seq_ms, 3)
    gil_par_round = round(gil_par_ms, 3)
    gil_speedup = round(gil_seq_round / max(1e-9, gil_par_round), 3)

    # 6c. Sweep-Line Verified Python ThreadPoolExecutor Sync vs Async Token BatchBayesOpt (R1-B01)
    # Records dispatch_ms, start_ms, finish_ms, commit_ms, ProposalToken identity, try_tell() status,
    # post-action token_state, and exact completed vs accepted vs model-integrated counts.
    lo6, hi6 = np.zeros(6), np.ones(6)
    py_async_rows: List[Dict[str, Any]] = []
    T_ms = ASYNC_BUDGET_MS
    budget_s = T_ms / 1000.0

    for seed in ASYNC_SEEDS:
        for mode in ("sync_pool", "async_tokens"):
            cfg = libga.BatchBayesOptConfig()
            cfg.batch_size = ASYNC_MAX_WORKERS
            cfg.max_in_flight = ASYNC_MAX_WORKERS
            cfg.init_samples = 8
            opt = libga.BatchBayesOpt(None, lo6, hi6, seed=seed, config=cfg)
            job_idx = 0
            pre_dispatch_cancelled = 0
            events: List[List[Any]] = []
            t_start = time.perf_counter()

            def _sim_eval(x_list: List[float], idx: int, _sd: int = seed) -> Tuple[int, int, float, float, float, List[float]]:
                st_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
                slow = async_job_is_slow(_sd, idx)
                time.sleep(0.020 if slow else 0.001)
                sc = eval_hartmann6(x_list)
                fin_ms = round(max(st_ms, (time.perf_counter() - t_start) * 1000.0), 4)
                return idx, slow, st_ms, fin_ms, float(sc), x_list

            with concurrent.futures.ThreadPoolExecutor(max_workers=ASYNC_MAX_WORKERS) as ex:
                if mode == "sync_pool":
                    batch_seq = 0
                    while (time.perf_counter() - t_start) * 1000.0 < T_ms:
                        X = opt.ask(ASYNC_MAX_WORKERS)
                        now_ask_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
                        if now_ask_ms > T_ms:
                            opt.cancel_ask()
                            break
                        batch_seq += 1
                        futs: List[Tuple[concurrent.futures.Future, float, int]] = []
                        for i in range(X.shape[0]):
                            disp_ms = (time.perf_counter() - t_start) * 1000.0
                            if disp_ms > T_ms:
                                break
                            futs.append((ex.submit(_sim_eval, X[i].tolist(), job_idx), disp_ms, i))
                            job_idx += 1
                        raw_batch: List[Tuple[int, int, float, float, float, float, int, List[float]]] = []
                        batch_scores: List[float] = []
                        for fut, disp_ms, slot_i in futs:
                            idx_e, slow_e, st_ms, fin_ms, sc, xl = fut.result()
                            if st_ms < disp_ms:
                                st_ms = disp_ms
                                fin_ms = max(fin_ms, st_ms)
                            raw_batch.append((idx_e, slow_e, disp_ms, st_ms, fin_ms, sc, slot_i, xl))
                            batch_scores.append(sc)
                        all_before_T = len(futs) == len(X) and all(it[4] <= T_ms for it in raw_batch) and (
                            (time.perf_counter() - t_start) * 1000.0 <= T_ms
                        )
                        if all_before_T:
                            ev_before = opt.evaluations
                            opt.tell_batch(X, np.array(batch_scores, dtype=np.float64))
                            require(opt.evaluations == ev_before + len(raw_batch), "sync tell_batch eval count mismatch")
                            tell_outcome = "batch_committed"
                            state_after = "committed"
                            integ_flag = 1
                        else:
                            opt.cancel_ask()
                            tell_outcome = "batch_cancelled"
                            state_after = "cancelled"
                            integ_flag = 0
                        cmt_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
                        max_fin_b = max(it[4] for it in raw_batch)
                        if cmt_ms < max_fin_b:
                            cmt_ms = max_fin_b
                        for idx_e, slow_e, disp_ms, st_ms, fin_ms, sc, slot_i, xl in raw_batch:
                            events.append([
                                idx_e, slow_e, disp_ms, st_ms, fin_ms, cmt_ms, sc,
                                [batch_seq, slot_i, 0], tell_outcome, state_after, integ_flag, xl,
                            ])
                else:
                    in_flight: Dict[concurrent.futures.Future, Tuple[Any, float]] = {}
                    while (time.perf_counter() - t_start) * 1000.0 < T_ms and len(in_flight) < ASYNC_MAX_WORKERS:
                        tok, xv = opt.ask_async()
                        if not tok.valid():
                            break
                        require(tok.owner_id == opt.instance_id and opt.token_state(tok) == libga.AsyncTokenState.active,
                                "newly issued async token must be active and owned by optimizer")
                        disp_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
                        if disp_ms <= T_ms:
                            in_flight[ex.submit(_sim_eval, xv.tolist(), job_idx)] = (tok, disp_ms)
                            job_idx += 1
                        else:
                            require(opt.cancel(tok) is True, "failed to cancel post-deadline pre-dispatch token")
                            pre_dispatch_cancelled += 1
                            break

                    while in_flight:
                        done_set, _ = concurrent.futures.wait(
                            in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                        )
                        for fut in done_set:
                            tok, disp_ms = in_flight.pop(fut)
                            idx_e, slow_e, st_ms, fin_ms, sc, xl = fut.result()
                            if st_ms < disp_ms:
                                st_ms = disp_ms
                                fin_ms = max(fin_ms, st_ms)
                            require(opt.token_state(tok) == libga.AsyncTokenState.active,
                                    "in-flight token was not active on completion")
                            if fin_ms <= T_ms:
                                ev_before = opt.evaluations
                                st_tell = opt.try_tell(tok, sc)
                                st_after = opt.token_state(tok)
                                require(st_tell == libga.AsyncTellStatus.accepted
                                        and st_after == libga.AsyncTokenState.completed
                                        and opt.evaluations == ev_before + 1,
                                        "try_tell() on active token did not transition to completed +1 evaluation")
                                tell_outcome = st_tell.name
                                state_after = st_after.name
                                integ_flag = 1
                            else:
                                ok_cancel = opt.cancel(tok)
                                st_after = opt.token_state(tok)
                                require(ok_cancel is True and st_after == libga.AsyncTokenState.cancelled,
                                        "cancel() on late token did not transition to cancelled")
                                tell_outcome = "cancelled"
                                state_after = st_after.name
                                integ_flag = 0

                            cmt_ms = round(max(fin_ms, (time.perf_counter() - t_start) * 1000.0), 4)
                            events.append([
                                idx_e, slow_e, disp_ms, st_ms, fin_ms, cmt_ms, sc,
                                [int(tok.batch_id), int(tok.slot), int(tok.generation)],
                                tell_outcome, state_after, integ_flag, xl,
                            ])

                            if integ_flag == 1 and (time.perf_counter() - t_start) * 1000.0 < T_ms:
                                tok2, xv2 = opt.ask_async()
                                if tok2.valid():
                                    disp2 = round((time.perf_counter() - t_start) * 1000.0, 4)
                                    if disp2 <= T_ms:
                                        in_flight[ex.submit(_sim_eval, xv2.tolist(), job_idx)] = (tok2, disp2)
                                        job_idx += 1
                                    else:
                                        require(opt.cancel(tok2) is True, "failed to cancel late refill token")
                                        pre_dispatch_cancelled += 1
                    require(opt.cancel_all_async() == 0 and opt.async_in_flight == 0,
                            "unexpected residual async tokens after pool drain")

            total_ms = round(max(
                (time.perf_counter() - t_start) * 1000.0,
                max((ev[5] for ev in events), default=0.0),
            ), 4)
            events.sort(key=lambda e: e[0])
            adm = [e for e in events if e[4] <= T_ms]
            integ = [e for e in events if e[10] == 1]
            require(len(adm) >= 1, f"suite6c {mode}/s{seed} produced 0 admissible events")
            require(len(integ) == int(opt.evaluations) == int(opt.external_observations),
                    "integrated event count disagreed with optimizer evaluations")

            # Sweep-line active worker and in-flight token concurrency (R1-B01)
            eps_sw = 0.0002
            w_sweep: List[Tuple[float, int]] = []
            if_sweep: List[Tuple[float, int]] = []
            for ev in events:
                if ev[4] - eps_sw > ev[3] + eps_sw:
                    w_sweep.append((ev[3] + eps_sw, +1))
                    w_sweep.append((ev[4] - eps_sw, -1))
                if ev[5] - eps_sw > ev[2] + eps_sw:
                    if_sweep.append((ev[2] + eps_sw, +1))
                    if_sweep.append((ev[5] - eps_sw, -1))
            w_sweep.sort(key=lambda t: (t[0], t[1]))
            cur_w = peak_w = 0
            for _, dlt in w_sweep:
                cur_w += dlt
                if cur_w > peak_w:
                    peak_w = cur_w
            peak_w = max(1, peak_w)

            if_sweep.sort(key=lambda t: (t[0], t[1]))
            cur_if = peak_if = 0
            for _, dlt in if_sweep:
                cur_if += dlt
                if cur_if > peak_if:
                    peak_if = cur_if
            peak_if = max(1, peak_if)

            best_ev = min(adm, key=lambda e: e[6])
            best_int_ev = min(integ, key=lambda e: e[6]) if integ else None
            if best_int_ev is not None:
                require(opt.has_best and abs(float(opt.best_score) - float(best_int_ev[6])) <= 1e-12,
                        "optimizer best_score disagreed with integrated trace best")

            win_busy = round(sum(max(0.0, min(e[4], T_ms) - min(e[3], T_ms)) for e in events), 4)
            tot_busy = round(sum(e[4] - e[3] for e in events), 4)
            # UNCLAMPED utilization (no `min(1.0, ...)` masking concurrency > 4, R1-B01!)
            win_util = round(win_busy / (float(ASYNC_MAX_WORKERS) * T_ms), 4)
            drain_util = round(tot_busy / (float(ASYNC_MAX_WORKERS) * total_ms), 4)

            py_async_rows.append({
                "seed": seed,
                "mode": mode,
                "budget_ms": T_ms,
                "max_workers": ASYNC_MAX_WORKERS,
                "max_active_workers": peak_w,
                "max_in_flight": peak_if,
                "done_le_T": len(adm),
                "accepted_count": len(integ),
                "integrated_count": len(integ),
                "cancelled_count": len(events) - len(integ),
                "pre_dispatch_cancelled": pre_dispatch_cancelled,
                "async_proposals_issued": int(opt.async_proposals_issued),
                "async_completions": int(opt.async_completions),
                "async_cancellations": int(opt.async_cancellations),
                "total_events": len(events),
                "admissible_best_score": float(best_ev[6]),
                "admissible_best_x": best_ev[11],
                "integrated_best_score": float(best_int_ev[6]) if best_int_ev is not None else None,
                "integrated_best_x": best_int_ev[11] if best_int_ev is not None else None,
                "elapsed_ms": total_ms,
                "window_busy_ms": win_busy,
                "total_busy_ms": tot_busy,
                "window_util": win_util,
                "full_drain_util": drain_util,
                "events": events,
            })

    suite6 = {
        "cpp_vs_py_parity": {
            "lshade_ackley10_2000": parity_ls,
            "bayesopt_hartmann6_100": parity_bo,
        },
        "gil_release_tsp_4x_a280_fixed_work": {
            "num_threads": len(GIL_SEEDS),
            "logical_cpus": logical_cpus,
            "hardware_concurrency_ceiling": hw_ceiling,
            "work_per_solver": GIL_WORK_PER_SOLVER,
            "seq_4x_ms": gil_seq_round,
            "par_4x_ms": gil_par_round,
            "wallclock_speedup": gil_speedup,
            "hardware_parallel_efficiency": round(gil_speedup / float(hw_ceiling), 4),
            "seq_scores": seq_scores,
            "par_scores": par_scores,
            "seq_runs": seq_runs,
            "par_runs": par_runs,
        },
        "py_async_bimodal": py_async_rows,
    }

    cxx_ver = subprocess.check_output([cxx, "--version"], text=True).splitlines()[0].strip()
    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "headers_digest": build_chain["headers_digest"],
            "python_bindings_digest": build_chain["python_bindings_digest"],
            "source_tree_digest": build_chain["source_tree_digest"],
            "build_backend": "scikit_build_core.build",
            "sdist_filename": build_chain["sdist_filename"],
            "sdist_sha256": build_chain["sdist_sha256"],
            "wheel_filename": build_chain["wheel_filename"],
            "wheel_sha256": build_chain["wheel_sha256"],
            "wheel_extension_member": build_chain["wheel_extension_member"],
            "wheel_extension_sha256": build_chain["wheel_extension_sha256"],
            "extension_filename": ext_path.name,
            "extension_sha256": ext_sha256,
            "embedded_headers_digest": str(bi["headers_digest"]),
            "embedded_bindings_digest": str(bi["python_bindings_digest"]),
            "embedded_source_tree_digest": str(bi["source_tree_digest"]),
            "embedded_compiler": str(bi["compiler"]),
            "embedded_build_type": str(bi["build_type"]),
            "embedded_stamp_verified": True,
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_sha256": dataset_sha256,
            "platform": f"{platform.system()} {platform.machine()}",
            "logical_cpus": logical_cpus,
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

def verify_results(data: Dict[str, Any], repo: Path, verify_installed_ext: bool = False) -> None:
    require(isinstance(data, dict), "results.json must be a JSON object")
    require(data.get("schema_version") == SCHEMA_VERSION,
            f"schema_version mismatch: {data.get('schema_version')} != {SCHEMA_VERSION}")

    prov = data.get("provenance")
    require(isinstance(prov, dict), "missing provenance")

    # R1-B03: Strict 64-hex SHA-256 format + 5-link provenance chain verification
    for sha_key in (
        "headers_digest",
        "python_bindings_digest",
        "source_tree_digest",
        "sdist_sha256",
        "wheel_sha256",
        "wheel_extension_sha256",
        "extension_sha256",
        "embedded_headers_digest",
        "embedded_bindings_digest",
        "embedded_source_tree_digest",
        "script_sha256",
    ):
        require(is_sha256_hex(prov.get(sha_key)), f"missing/invalid 64-hex SHA-256 in provenance.{sha_key}")

    exp_hdr = compute_headers_digest(repo)
    exp_py = compute_python_bindings_digest(repo)
    exp_tree = compute_source_tree_digest(exp_hdr, exp_py)

    require(prov["headers_digest"] == exp_hdr, "headers_digest mismatch vs include/ on disk")
    require(prov["python_bindings_digest"] == exp_py,
            "python_bindings_digest mismatch vs python/ + pyproject.toml on disk")
    require(prov["source_tree_digest"] == exp_tree, "source_tree_digest mismatch vs headers+bindings digests")
    require(prov["embedded_headers_digest"] == exp_hdr,
            "embedded_headers_digest in compiled _libga mismatch vs headers_digest")
    require(prov["embedded_bindings_digest"] == exp_py,
            "embedded_bindings_digest in compiled _libga mismatch vs python_bindings_digest")
    require(prov["embedded_source_tree_digest"] == exp_tree,
            "embedded_source_tree_digest in compiled _libga mismatch vs source_tree_digest")
    require(prov.get("embedded_stamp_verified") is True, "embedded_stamp_verified must be True")
    require(prov["wheel_extension_sha256"] == prov["extension_sha256"],
            "loaded extension_sha256 mismatch vs wheel_extension_sha256")
    require(len({prov["sdist_sha256"], prov["wheel_sha256"], prov["extension_sha256"], prov["source_tree_digest"]}) == 4,
            "forged/colliding sdist, wheel, extension, and source_tree SHA-256 digests")

    sdist_fn = prov.get("sdist_filename")
    wheel_fn = prov.get("wheel_filename")
    w_ext_mem = prov.get("wheel_extension_member")
    ext_fn = prov.get("extension_filename")
    require(isinstance(sdist_fn, str) and sdist_fn.startswith("libga-") and sdist_fn.endswith(".tar.gz"),
            f"invalid sdist_filename {sdist_fn!r}")
    require(isinstance(wheel_fn, str) and wheel_fn.startswith("libga-") and wheel_fn.endswith(".whl"),
            f"invalid wheel_filename {wheel_fn!r}")
    require(isinstance(w_ext_mem, str) and w_ext_mem.startswith("libga/_libga")
            and (w_ext_mem.endswith(".so") or w_ext_mem.endswith(".pyd") or w_ext_mem.endswith(".dylib")),
            f"invalid wheel_extension_member {w_ext_mem!r}")
    require(isinstance(ext_fn, str) and ext_fn == Path(w_ext_mem).name,
            f"extension_filename {ext_fn!r} mismatch vs wheel_extension_member {w_ext_mem!r}")
    require(is_strict_int(prov.get("logical_cpus")) and prov["logical_cpus"] >= 1,
            "invalid provenance.logical_cpus")
    require(prov["script_sha256"] == sha256_file(repo / "benchmarks/v8_1/report.py"),
            "script_sha256 mismatch vs benchmarks/v8_1/report.py on disk")

    if verify_installed_ext:
        import libga
        import libga._libga as _ext
        live_ext_p = Path(_ext.__file__).resolve()
        live_bytes = live_ext_p.read_bytes()
        require(sha256_bytes(live_bytes) == prov["extension_sha256"],
                "installed _libga binary SHA-256 does not match results.json provenance.extension_sha256")
        require(libga.__headers_digest__ == exp_hdr and libga.__python_bindings_digest__ == exp_py,
                "installed _libga embedded digests do not match live source tree")
        require(expected_source_stamp(exp_hdr, exp_py, exp_tree).encode("ascii") in live_bytes,
                "installed _libga binary missing .rodata source stamp")

    ds_map = prov.get("dataset_sha256")
    require(isinstance(ds_map, dict) and set(ds_map.keys()) == set(EXPECTED_ROUTING_DATASETS),
            "dataset_sha256 manifest mismatch vs canonical 7 routing datasets")
    for rel in EXPECTED_ROUTING_DATASETS:
        require(is_sha256_hex(ds_map[rel]), f"invalid hex dataset SHA-256 for {rel}")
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
            require(is_strict_int(we) and (we == expected_budget if exact_budget or s not in ("scipy_de", "scipy_da") else 1 <= we <= expected_budget),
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
        require(is_strict_int(we) and (1 <= we <= 150 if r["solver"] == "scipy_de_cons" else we == 150), f"suite3 invalid wrapper_evals={we!r} on {key}")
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

    # Suite 5: Exact Canonical TSP & VRPTW Matrices + Cooperative Overshoot Verification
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
        exp_ov = round(max(0.0, float(r["solve_ms"]) - float(r["budget_s"]) * 1000.0), 3)
        require(is_strict_num(r.get("overshoot_ms")) and abs(float(r["overshoot_ms"]) - exp_ov) <= 0.002,
                f"suite5_tsp overshoot_ms formula mismatch on {key}")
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
            "suite5_vrptw row count mismatch")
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
        exp_ov = round(max(0.0, float(r["solve_ms"]) - float(r["budget_s"]) * 1000.0), 3)
        require(is_strict_num(r.get("overshoot_ms")) and abs(float(r["overshoot_ms"]) - exp_ov) <= 0.002,
                f"suite5_vrptw overshoot_ms formula mismatch on {key}")
        require(is_strict_num(r["elapsed_ms"]) and r["elapsed_ms"] >= r["solve_ms"],
                f"suite5_vrptw invalid elapsed_ms on {key}")
    require(seen_vrp == expected_vrp_keys, "suite5_vrptw missing expected keys")

    # Suite 6a: Full Evaluation-Sequence Trajectory Parity + Warmed Multi-Rep Overhead (R1-B04 & Sec. 4)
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
        require(is_strict_int(ent.get("warmup_reps")) and ent["warmup_reps"] == PARITY_WARMUP_REPS,
                f"suite6 {label} warmup_reps mismatch")
        require(is_strict_int(ent.get("timed_reps")) and ent["timed_reps"] == PARITY_TIMED_REPS,
                f"suite6 {label} timed_reps mismatch")

        cpp_reps = ent.get("cpp_reps_ms")
        py_reps = ent.get("py_reps_ms")
        require(isinstance(cpp_reps, list) and len(cpp_reps) == PARITY_TIMED_REPS
                and all(is_strict_num(v) and float(v) > 0.0 for v in cpp_reps),
                f"suite6 {label} invalid cpp_reps_ms")
        require(isinstance(py_reps, list) and len(py_reps) == PARITY_TIMED_REPS
                and all(is_strict_num(v) and float(v) > 0.0 for v in py_reps),
                f"suite6 {label} invalid py_reps_ms")

        sc_cpp = sorted(float(v) for v in cpp_reps)
        sc_py = sorted(float(v) for v in py_reps)
        exp_cpp_med = round(float(statistics.median(sc_cpp)), 3)
        exp_py_med = round(float(statistics.median(sc_py)), 3)
        exp_cpp_iqr = round(sc_cpp[11] - sc_cpp[3], 3)
        exp_py_iqr = round(sc_py[11] - sc_py[3], 3)

        require(is_strict_num(ent["cpp_ms"]) and abs(float(ent["cpp_ms"]) - exp_cpp_med) <= 0.002,
                f"suite6 {label} cpp_ms median mismatch vs cpp_reps_ms")
        require(is_strict_num(ent["py_ms"]) and abs(float(ent["py_ms"]) - exp_py_med) <= 0.002,
                f"suite6 {label} py_ms median mismatch vs py_reps_ms")
        require(is_strict_num(ent.get("cpp_iqr_ms")) and abs(float(ent["cpp_iqr_ms"]) - exp_cpp_iqr) <= 0.002,
                f"suite6 {label} cpp_iqr_ms mismatch")
        require(is_strict_num(ent.get("py_iqr_ms")) and abs(float(ent["py_iqr_ms"]) - exp_py_iqr) <= 0.002,
                f"suite6 {label} py_iqr_ms mismatch")

        exp_delta = round((float(ent["py_ms"]) - float(ent["cpp_ms"])) * 1000.0 / float(exp_evals), 3)
        require(is_strict_num(ent["delta_us_per_eval"]) and abs(float(ent["delta_us_per_eval"]) - exp_delta) <= 0.002,
                f"suite6 {label} delta_us_per_eval formula mismatch: {ent['delta_us_per_eval']} != {exp_delta}")

        dim, lo, hi, fn = CONT_SPECS[prob_name]
        bx = ent["py_best_x"]
        require(isinstance(bx, list) and len(bx) == dim, f"suite6 {label} py_best_x dim mismatch")
        for v, a, b in zip(bx, lo, hi):
            require(is_strict_num(v) and a - 1e-12 <= float(v) <= b + 1e-12, f"suite6 {label} py_best_x out of bounds")
        recomp_best = fn(bx)
        require(is_strict_num(ent["py_score"]) and abs(float(ent["py_score"]) - recomp_best) <= 1e-12 * max(1.0, abs(recomp_best)),
                f"suite6 {label} py_score mismatch vs recomputed")
        adiff = abs(float(ent["cpp_score"]) - float(ent["py_score"]))
        require(is_strict_num(ent["abs_diff"]) and abs(float(ent["abs_diff"]) - adiff) <= 1e-14,
                f"suite6 {label} abs_diff tampered")
        require(adiff <= 1e-12, f"suite6 {label} C++ vs Python score drift {adiff} > 1e-12")

        # Full evaluation-sequence trajectory verification (R1-B04)
        trace = ent.get("eval_trace")
        require(isinstance(trace, list) and len(trace) == exp_evals,
                f"suite6 {label} eval_trace length mismatch: expected {exp_evals}")
        require(is_strict_int(ent.get("matched_trajectory_steps")) and ent["matched_trajectory_steps"] == exp_evals,
                f"suite6 {label} matched_trajectory_steps != {exp_evals}")
        require(is_sha256_hex(ent.get("py_trajectory_sha256")) and is_sha256_hex(ent.get("cpp_trajectory_sha256")),
                f"suite6 {label} invalid final-state SHA-256 format")

        obs_max_dx = 0.0
        obs_max_dy = 0.0
        min_py_y = float("inf")
        min_cpp_y = float("inf")
        found_best_x = False
        for step_k, row_tr in enumerate(trace):
            require(isinstance(row_tr, list) and len(row_tr) == 4,
                    f"suite6 {label} malformed eval_trace entry at step {step_k}")
            xk, py_yk, cpp_yk, cx = row_tr
            require(isinstance(xk, list) and len(xk) == dim,
                    f"suite6 {label} eval_trace dim mismatch at step {step_k}")
            for v, a, b in zip(xk, lo, hi):
                require(is_strict_num(v) and a - 1e-12 <= float(v) <= b + 1e-12,
                        f"suite6 {label} eval_trace out of bounds at step {step_k}")
            require(is_strict_num(py_yk) and is_strict_num(cpp_yk) and isinstance(cx, list) and len(cx) == dim,
                    f"suite6 {label} non-numeric eval_trace scalar at step {step_k}")
            for v, a, b in zip(cx, lo, hi):
                require(is_strict_num(v) and a - 1e-12 <= float(v) <= b + 1e-12,
                        f"suite6 {label} C++ eval_trace out of bounds at step {step_k}")
            dx_f = max(abs(a - b) for a, b in zip(xk, cx))
            require(0.0 <= dx_f <= 1e-12,
                    f"suite6 {label} C++ vs Python coordinate trajectory drift {dx_f} at step {step_k}")
            rec_yk = fn(xk)
            require(abs(float(py_yk) - rec_yk) <= 1e-12 * max(1.0, abs(rec_yk)),
                    f"suite6 {label} eval_trace py_y mismatch vs recomputed at step {step_k}")
            rec_yk = fn(cx)
            require(abs(float(cpp_yk) - rec_yk) <= 1e-12 * max(1.0, abs(rec_yk)),
                    f"suite6 {label} eval_trace cpp_y mismatch vs recomputed at step {step_k}")
            dy_f = abs(float(py_yk) - float(cpp_yk))
            require(dy_f <= 1e-12, f"suite6 {label} eval_trace score drift {dy_f} at step {step_k}")
            if dx_f > obs_max_dx:
                obs_max_dx = dx_f
            if dy_f > obs_max_dy:
                obs_max_dy = dy_f
            if float(py_yk) < min_py_y:
                min_py_y = float(py_yk)
            if float(cpp_yk) < min_cpp_y:
                min_cpp_y = float(cpp_yk)
            if all(abs(float(a) - float(b)) <= 1e-15 for a, b in zip(xk, bx)):
                found_best_x = True

        require(found_best_x, f"suite6 {label} py_best_x not present in recorded eval_trace")
        require(abs(min_py_y - float(ent["py_score"])) <= 1e-14,
                f"suite6 {label} eval_trace min py_y != py_score")
        require(abs(min_cpp_y - float(ent["cpp_score"])) <= 1e-14,
                f"suite6 {label} eval_trace min cpp_y != cpp_score")
        require(is_strict_num(ent.get("max_coord_abs_diff"))
                and abs(float(ent["max_coord_abs_diff"]) - obs_max_dx) <= 1e-15,
                f"suite6 {label} max_coord_abs_diff mismatch vs eval_trace")
        require(is_strict_num(ent.get("max_eval_score_abs_diff"))
                and abs(float(ent["max_eval_score_abs_diff"]) - obs_max_dy) <= 1e-15,
                f"suite6 {label} max_eval_score_abs_diff mismatch vs eval_trace")
        require(ent["py_trajectory_sha256"] == compute_eval_trace_sha256(trace, use_cpp=False),
                f"suite6 {label} py_trajectory_sha256 mismatch")
        require(ent["cpp_trajectory_sha256"] == compute_eval_trace_sha256(trace, use_cpp=True),
                f"suite6 {label} cpp_trajectory_sha256 mismatch")

    # Suite 6b: Witness-Verified Equal-Work 4-Thread GIL Scaling (R1-B02)
    gil = s6["gil_release_tsp_4x_a280_fixed_work"]
    require(is_strict_int(gil.get("num_threads")) and gil["num_threads"] == len(GIL_SEEDS),
            "suite6 GIL num_threads mismatch")
    require(is_strict_int(gil.get("logical_cpus")) and gil["logical_cpus"] == prov["logical_cpus"],
            "suite6 GIL logical_cpus mismatch")
    exp_ceil = min(len(GIL_SEEDS), int(gil["logical_cpus"]))
    require(is_strict_int(gil.get("hardware_concurrency_ceiling")) and gil["hardware_concurrency_ceiling"] == exp_ceil,
            "suite6 GIL hardware_concurrency_ceiling mismatch")
    require(is_strict_int(gil["work_per_solver"]) and gil["work_per_solver"] == GIL_WORK_PER_SOLVER,
            "suite6 GIL work mismatch")
    require(is_strict_num(gil["seq_4x_ms"]) and gil["seq_4x_ms"] > 0.0, "suite6 GIL seq_4x_ms invalid")
    require(is_strict_num(gil["par_4x_ms"]) and gil["par_4x_ms"] > 0.0, "suite6 GIL par_4x_ms invalid")
    exp_sp = round(float(gil["seq_4x_ms"]) / float(gil["par_4x_ms"]), 3)
    require(is_strict_num(gil["wallclock_speedup"]) and abs(float(gil["wallclock_speedup"]) - exp_sp) <= 0.002,
            "suite6 GIL wallclock_speedup formula mismatch")
    exp_eff = round(float(gil["wallclock_speedup"]) / float(exp_ceil), 4)
    require(is_strict_num(gil.get("hardware_parallel_efficiency"))
            and abs(float(gil["hardware_parallel_efficiency"]) - exp_eff) <= 0.002,
            "suite6 GIL hardware_parallel_efficiency formula mismatch")

    if "benchmarks/data/a280.txt" not in tsp_cache:
        tsp_cache["benchmarks/data/a280.txt"] = load_tsp_file(repo / "benchmarks/data/a280.txt")
    a280_pts_ver = tsp_cache["benchmarks/data/a280.txt"]

    seq_runs_v = gil.get("seq_runs")
    par_runs_v = gil.get("par_runs")
    require(isinstance(seq_runs_v, list) and len(seq_runs_v) == len(GIL_SEEDS)
            and isinstance(par_runs_v, list) and len(par_runs_v) == len(GIL_SEEDS),
            "suite6 GIL missing 4 seq_runs and 4 par_runs witness records")

    def _verify_gil_run_witness(rw: Any, exp_seed: int, label_w: str) -> float:
        require(isinstance(rw, dict), f"suite6 GIL {label_w} must be a dict")
        require(is_strict_int(rw.get("seed")) and rw["seed"] == exp_seed,
                f"suite6 GIL {label_w} seed mismatch")
        require(is_strict_int(rw.get("work_limit")) and rw["work_limit"] == GIL_WORK_PER_SOLVER,
                f"suite6 GIL {label_w} work_limit mismatch")
        wc = rw.get("work_consumed")
        require(is_strict_int(wc) and GIL_WORK_PER_SOLVER <= wc <= GIL_WORK_PER_SOLVER + 200000,
                f"suite6 GIL {label_w} invalid work_consumed={wc!r}")
        st = rw.get("stats")
        require(isinstance(st, dict), f"suite6 GIL {label_w} missing stats")
        for sk in ("children", "accepted", "duplicates", "renewals", "improvements", "migrations"):
            require(is_strict_int(st.get(sk)) and st[sk] >= 0, f"suite6 GIL {label_w} invalid stats.{sk}")
        require(st["children"] > 0 and st["accepted"] > 0 and st["migrations"] == 0,
                f"suite6 GIL {label_w} implausible engine stats")
        recomp_len = verify_tsp_tour(a280_pts_ver, rw.get("best_tour"), True)
        require(is_strict_num(rw.get("reported_score")) and float(rw["reported_score"]) == recomp_len,
                f"suite6 GIL {label_w} reported_score mismatch vs recomputed a280 tour length ({recomp_len})")
        require(is_strict_num(rw.get("verified_score")) and float(rw["verified_score"]) == recomp_len,
                f"suite6 GIL {label_w} verified_score mismatch vs recomputed a280 tour length ({recomp_len})")
        exp_fp = compute_gil_run_fingerprint(exp_seed, wc, st, rw["best_tour"])
        require(is_sha256_hex(rw.get("run_fingerprint_sha256")) and rw["run_fingerprint_sha256"] == exp_fp,
                f"suite6 GIL {label_w} run_fingerprint_sha256 mismatch")
        return recomp_len

    rec_seq_scores: List[float] = []
    rec_par_scores: List[float] = []
    for k, exp_sd in enumerate(GIL_SEEDS):
        s_len = _verify_gil_run_witness(seq_runs_v[k], exp_sd, f"seq_runs[{k}]")
        p_len = _verify_gil_run_witness(par_runs_v[k], exp_sd, f"par_runs[{k}]")
        rec_seq_scores.append(s_len)
        rec_par_scores.append(p_len)
        # Equal-work proof: exact work, engine stats, tour, score, and final-state SHA-256!
        require(seq_runs_v[k]["work_consumed"] == par_runs_v[k]["work_consumed"]
                and seq_runs_v[k]["stats"] == par_runs_v[k]["stats"]
                and seq_runs_v[k]["best_tour"] == par_runs_v[k]["best_tour"]
                and seq_runs_v[k]["run_fingerprint_sha256"] == par_runs_v[k]["run_fingerprint_sha256"],
                f"suite6 GIL equal-work divergence between seq_runs[{k}] and par_runs[{k}]")

    require(gil.get("seq_scores") == rec_seq_scores and gil.get("par_scores") == rec_par_scores,
            "suite6 GIL summary seq_scores/par_scores mismatch vs verified tour witnesses")

    # Suite 6c: Sweep-Line Temporal Feasibility & Token-State Verification of Async Traces (R1-B01)
    py_a = s6["py_async_bimodal"]
    exp_a_keys = {(sd, m) for sd in ASYNC_SEEDS for m in ("sync_pool", "async_tokens")}
    require(isinstance(py_a, list) and len(py_a) == len(exp_a_keys), "suite6 py_async_bimodal row count mismatch")
    seen_a = set()
    eps_t = 0.0003  # 0.3 us rounding slack for 4-decimal timestamps
    for r in py_a:
        require(is_strict_int(r["seed"]), f"suite6 py_async non-int seed {r['seed']!r}")
        mode = r["mode"]
        key = (r["seed"], mode)
        require(key in exp_a_keys and key not in seen_a, f"suite6 py_async invalid/dup key {key}")
        seen_a.add(key)
        T_ms = float(r["budget_ms"])
        require(T_ms == ASYNC_BUDGET_MS, f"suite6 py_async budget_ms mismatch on {key}")
        require(is_strict_int(r.get("max_workers")) and r["max_workers"] == ASYNC_MAX_WORKERS,
                f"suite6 py_async max_workers mismatch on {key}")
        require(is_strict_num(r["elapsed_ms"]) and r["elapsed_ms"] > 0.0,
                f"suite6 py_async elapsed_ms invalid on {key}")
        elapsed_ms = float(r["elapsed_ms"])

        evs = r["events"]
        require(isinstance(evs, list) and len(evs) >= 1, f"suite6 py_async empty events on {key}")
        require(is_strict_int(r["total_events"]) and r["total_events"] == len(evs),
                f"suite6 py_async total_events mismatch on {key}")

        adm_events: List[List[Any]] = []
        integ_events: List[List[Any]] = []
        win_busy = 0.0
        tot_busy = 0.0
        prev_disp_ms = -eps_t
        max_fin_seen = 0.0
        max_cmt_seen = 0.0
        w_sweep_v: List[Tuple[float, int]] = []
        if_sweep_v: List[Tuple[float, int]] = []
        seen_async_gens = set()

        for idx_i, ev in enumerate(evs):
            require(isinstance(ev, list) and len(ev) == 12, f"suite6 py_async bad event shape on {key}")
            (
                j_idx, slow_flag, disp_ms, st_ms, fin_ms, cmt_ms,
                sc, tok_meta, tell_outcome, state_after, integ_flag, xl
            ) = ev
            require(is_strict_int(j_idx) and j_idx == idx_i, f"suite6 py_async non-contiguous job_idx on {key}")
            require(is_strict_int(slow_flag) and slow_flag == async_job_is_slow(r["seed"], j_idx),
                    f"suite6 py_async slow schedule mismatch on {key} job {j_idx}")
            for ts_v in (disp_ms, st_ms, fin_ms, cmt_ms):
                require(is_strict_num(ts_v), f"suite6 py_async non-numeric timestamp on {key} job {j_idx}")
            disp_f, st_f, fin_f, cmt_f = float(disp_ms), float(st_ms), float(fin_ms), float(cmt_ms)

            # Causal per-event ordering, monotonic dispatch, deadline-bounded dispatch, and total duration bound!
            require(-eps_t <= disp_f <= T_ms + eps_t,
                    f"suite6 py_async post-deadline or negative dispatch {disp_f} on {key} job {j_idx}")
            require(disp_f + eps_t >= prev_disp_ms,
                    f"suite6 py_async non-monotonic dispatch order on {key} job {j_idx}")
            prev_disp_ms = disp_f
            require(disp_f <= st_f + eps_t and st_f <= fin_f and fin_f <= cmt_f + eps_t,
                    f"suite6 py_async causal timestamp violation on {key} job {j_idx}")
            require(fin_f <= elapsed_ms + eps_t and cmt_f <= elapsed_ms + eps_t,
                    f"suite6 py_async elapsed_ms {elapsed_ms} < event finish/commit ({fin_f}/{cmt_f}) on {key} job {j_idx}")
            if fin_f > max_fin_seen:
                max_fin_seen = fin_f
            if cmt_f > max_cmt_seen:
                max_cmt_seen = cmt_f

            dur_ms = fin_f - st_f
            min_dur = 18.0 if slow_flag else 0.7
            require(dur_ms >= min_dur, f"suite6 py_async event duration {dur_ms:.3f} < {min_dur} on {key} job {j_idx}")

            # Token metadata & try_tell / token_state / model-integration contract
            require(isinstance(tok_meta, list) and len(tok_meta) == 3 and all(is_strict_int(t) for t in tok_meta),
                    f"suite6 py_async invalid token metadata on {key} job {j_idx}")
            require(is_strict_int(integ_flag) and integ_flag in (0, 1),
                    f"suite6 py_async invalid integrated flag on {key} job {j_idx}")
            if mode == "async_tokens":
                b_id, slot_id, gen_id = tok_meta
                require(b_id >= 1 and 0 <= slot_id < ASYNC_MAX_WORKERS and gen_id >= 1,
                        f"suite6 py_async invalid ProposalToken fields on {key} job {j_idx}")
                require(gen_id not in seen_async_gens, f"suite6 py_async duplicate token generation on {key}")
                seen_async_gens.add(gen_id)
                if fin_f <= T_ms:
                    require(tell_outcome == "accepted" and state_after == "completed" and integ_flag == 1,
                            f"suite6 py_async admissible async job must be accepted/completed/integrated on {key} job {j_idx}")
                else:
                    require(tell_outcome == "cancelled" and state_after == "cancelled" and integ_flag == 0,
                            f"suite6 py_async post-deadline async job must be cancelled/not-integrated on {key} job {j_idx}")
            else:
                b_seq, slot_id, gen_zero = tok_meta
                require(b_seq >= 1 and 0 <= slot_id < ASYNC_MAX_WORKERS and gen_zero == 0,
                        f"suite6 py_async invalid sync slot metadata on {key} job {j_idx}")
                if integ_flag == 1:
                    require(tell_outcome == "batch_committed" and state_after == "committed" and fin_f <= T_ms + eps_t,
                            f"suite6 py_async invalid committed sync job on {key} job {j_idx}")
                else:
                    require(tell_outcome == "batch_cancelled" and state_after == "cancelled",
                            f"suite6 py_async invalid cancelled sync job on {key} job {j_idx}")

            require(isinstance(xl, list) and len(xl) == 6, f"suite6 py_async x dim mismatch on {key} job {j_idx}")
            for v in xl:
                require(is_strict_num(v) and -1e-12 <= float(v) <= 1.0 + 1e-12,
                        f"suite6 py_async x out of bounds on {key} job {j_idx}")
            recomp = eval_hartmann6(xl)
            require(is_strict_num(sc) and abs(float(sc) - recomp) <= 1e-10 * max(1.0, abs(recomp)),
                    f"suite6 py_async event score mismatch on {key} job {j_idx}")

            tot_busy += dur_ms
            win_busy += max(0.0, min(fin_f, T_ms) - min(st_f, T_ms))
            if fin_f <= T_ms:
                adm_events.append(ev)
            if integ_flag == 1:
                integ_events.append(ev)

            if fin_f - 0.0002 > st_f + 0.0002:
                w_sweep_v.append((st_f + 0.0002, +1))
                w_sweep_v.append((fin_f - 0.0002, -1))
            if cmt_f - 0.0002 > disp_f + 0.0002:
                if_sweep_v.append((disp_f + 0.0002, +1))
                if_sweep_v.append((cmt_f - 0.0002, -1))

        # Synchronous batch barrier check
        if mode == "sync_pool":
            # A deadline may interrupt dispatch of the final batch. Only cancelled tails are valid.
            for b0 in range(0, len(evs), ASYNC_MAX_WORKERS):
                grp = evs[b0 : b0 + ASYNC_MAX_WORKERS]
                cmt0 = float(grp[0][5])
                out0 = grp[0][8]
                int0 = grp[0][10]
                if len(grp) < ASYNC_MAX_WORKERS:
                    require(int0 == 0 and cmt0 >= T_ms - eps_t,
                            f"suite6 py_async invalid partial final batch on {key}")
                for slot, g_ev in enumerate(grp):
                    require(g_ev[7] == [b0 // ASYNC_MAX_WORKERS + 1, slot, 0],
                            f"suite6 py_async invalid sync batch order on {key}")
                    require(abs(float(g_ev[5]) - cmt0) <= eps_t and g_ev[8] == out0 and g_ev[10] == int0,
                            f"suite6 py_async sync_pool broke batch commit barrier on {key}")
                if b0 + ASYNC_MAX_WORKERS < len(evs):
                    next_disp = float(evs[b0 + ASYNC_MAX_WORKERS][2])
                    require(next_disp + eps_t >= cmt0,
                            f"suite6 py_async sync_pool overlapping batch dispatch before prior commit on {key}")

        # Sweep-line peak active workers <= 4 and peak in-flight tokens <= 4 (R1-B01!)
        w_sweep_v.sort(key=lambda pair: (pair[0], pair[1]))
        cur_w = peak_w = 0
        for _, dlt in w_sweep_v:
            cur_w += dlt
            if cur_w > peak_w:
                peak_w = cur_w
        peak_w = max(1, peak_w)
        require(peak_w <= ASYNC_MAX_WORKERS,
                f"suite6 py_async physical concurrency violation on {key}: {peak_w} active workers > {ASYNC_MAX_WORKERS}")
        require(is_strict_int(r.get("max_active_workers"))
                and 1 <= r["max_active_workers"] <= ASYNC_MAX_WORKERS
                and abs(r["max_active_workers"] - peak_w) <= 1,
                f"suite6 py_async max_active_workers mismatch on {key}: reported {r.get('max_active_workers')} vs {peak_w}")

        if_sweep_v.sort(key=lambda pair: (pair[0], pair[1]))
        cur_if = peak_if = 0
        for _, dlt in if_sweep_v:
            cur_if += dlt
            if cur_if > peak_if:
                peak_if = cur_if
        peak_if = max(1, peak_if)
        require(peak_if <= ASYNC_MAX_WORKERS,
                f"suite6 py_async in-flight token capacity exceeded on {key}: {peak_if} > {ASYNC_MAX_WORKERS}")
        require(is_strict_int(r.get("max_in_flight"))
                and 1 <= r["max_in_flight"] <= ASYNC_MAX_WORKERS
                and abs(r["max_in_flight"] - peak_if) <= 1,
                f"suite6 py_async max_in_flight mismatch on {key}")

        # Completed vs accepted vs integrated accounting & conservation laws
        require(is_strict_int(r["done_le_T"]) and r["done_le_T"] == len(adm_events) and len(adm_events) >= 1,
                f"suite6 py_async done_le_T mismatch on {key}: reported {r['done_le_T']} != recomputed {len(adm_events)}")
        require(is_strict_int(r.get("accepted_count")) and r["accepted_count"] == len(integ_events),
                f"suite6 py_async accepted_count mismatch on {key}")
        require(is_strict_int(r.get("integrated_count")) and r["integrated_count"] == len(integ_events),
                f"suite6 py_async integrated_count mismatch on {key}")
        require(is_strict_int(r.get("cancelled_count")) and r["cancelled_count"] == len(evs) - len(integ_events),
                f"suite6 py_async cancelled_count mismatch on {key}")
        require(r["integrated_count"] <= r["done_le_T"],
                f"suite6 py_async integrated_count > done_le_T on {key}")
        require(is_strict_int(r.get("pre_dispatch_cancelled")) and r["pre_dispatch_cancelled"] >= 0,
                f"suite6 py_async invalid pre_dispatch_cancelled on {key}")

        if mode == "async_tokens":
            require(r["integrated_count"] == r["done_le_T"],
                    f"suite6 py_async async_tokens integrated_count != done_le_T on {key}")
            require(is_strict_int(r.get("async_proposals_issued"))
                    and r["async_proposals_issued"] == len(evs) + r["pre_dispatch_cancelled"],
                    f"suite6 py_async async_proposals_issued conservation mismatch on {key}")
            require(is_strict_int(r.get("async_completions")) and r["async_completions"] == len(integ_events),
                    f"suite6 py_async async_completions mismatch on {key}")
            require(is_strict_int(r.get("async_cancellations"))
                    and r["async_cancellations"] == r["cancelled_count"] + r["pre_dispatch_cancelled"],
                    f"suite6 py_async async_cancellations conservation mismatch on {key}")
        else:
            require(r["pre_dispatch_cancelled"] == 0
                    and r.get("async_proposals_issued") == 0
                    and r.get("async_completions") == 0
                    and r.get("async_cancellations") == 0,
                    f"suite6 py_async sync_pool unexpected async token counters on {key}")

        best_ev = min(adm_events, key=lambda e: e[6])
        require(is_strict_num(r["admissible_best_score"]) and abs(float(r["admissible_best_score"]) - best_ev[6]) <= 1e-12,
                f"suite6 py_async admissible_best_score mismatch on {key}")
        require(r["admissible_best_x"] == best_ev[11], f"suite6 py_async admissible_best_x mismatch on {key}")

        if integ_events:
            best_int = min(integ_events, key=lambda e: e[6])
            require(is_strict_num(r.get("integrated_best_score"))
                    and abs(float(r["integrated_best_score"]) - best_int[6]) <= 1e-12
                    and r.get("integrated_best_x") == best_int[11],
                    f"suite6 py_async integrated_best mismatch on {key}")
        else:
            require(r.get("integrated_best_score") is None and r.get("integrated_best_x") is None,
                    f"suite6 py_async non-null integrated_best with 0 integrated events on {key}")

        # Unclamped physical utilization checks (rejects > 100% impossible utilization!)
        require(is_strict_num(r.get("window_busy_ms")) and abs(float(r["window_busy_ms"]) - win_busy) <= 0.01,
                f"suite6 py_async window_busy_ms mismatch on {key}")
        require(is_strict_num(r.get("total_busy_ms")) and abs(float(r["total_busy_ms"]) - tot_busy) <= 0.01,
                f"suite6 py_async total_busy_ms mismatch on {key}")

        raw_win_util = win_busy / (float(ASYNC_MAX_WORKERS) * T_ms)
        raw_drain_util = tot_busy / (float(ASYNC_MAX_WORKERS) * elapsed_ms)
        require(0.0 < raw_win_util <= 1.0002 and 0.0 < raw_drain_util <= 1.0002,
                f"suite6 py_async impossible worker utilization (>100%) on {key}: win={raw_win_util:.4f}, drain={raw_drain_util:.4f}")
        exp_util = round(raw_win_util, 4)
        exp_drain = round(raw_drain_util, 4)
        require(is_strict_num(r["window_util"]) and 0.0 < float(r["window_util"]) <= 1.0002
                and abs(float(r["window_util"]) - exp_util) <= 1e-3,
                f"suite6 py_async window_util mismatch on {key}: reported {r['window_util']} != recomputed {exp_util}")
        require(is_strict_num(r.get("full_drain_util")) and 0.0 < float(r["full_drain_util"]) <= 1.0002
                and abs(float(r["full_drain_util"]) - exp_drain) <= 1e-3,
                f"suite6 py_async full_drain_util mismatch on {key}: reported {r.get('full_drain_util')} != recomputed {exp_drain}")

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
        f"- **1. Source Snapshot**:",
        f"  - C++ Core Headers SHA-256 (`include/`): `{prov['headers_digest'][:16]}...` (zero changes to the C++17 header-only core vs V8.0b `afae11b`)",
        f"  - Python Bindings & Packaging SHA-256 (`pyproject.toml` + `python/`): `{prov['python_bindings_digest'][:16]}...`",
        f"  - Combined Source-Tree SHA-256: `{prov['source_tree_digest'][:16]}...`",
        f"- **2. Hermetic Build & Artifacts (`{prov['build_backend']}`)**:",
        f"  - Isolated sdist (`{prov['sdist_filename']}`): `{prov['sdist_sha256'][:16]}...`",
        f"  - Produced wheel (`{prov['wheel_filename']}`): `{prov['wheel_sha256'][:16]}...` (member `{prov['wheel_extension_member']}` SHA-256 `{prov['wheel_extension_sha256'][:16]}...`)",
        f"- **3. Loaded Extension & Embedded Compile-Time Stamp**:",
        f"  - Loaded Binary (`{prov['extension_filename']}`): `{prov['extension_sha256'][:16]}...` (matches wheel member `100%`)",
        f"  - Embedded `.rodata` & `__build_info__` Digests: headers `{prov['embedded_headers_digest'][:16]}...`, bindings `{prov['embedded_bindings_digest'][:16]}...`, tree `{prov['embedded_source_tree_digest'][:16]}...` (`{prov['embedded_compiler']}`, `{prov['embedded_build_type']}`)",
        f"- **Toolchain / Platform**: `{prov['compiler']}` on `{prov['platform']}` (`{prov['logical_cpus']}` logical CPUs)",
        f"- **Exact Package Versions**: `libga {vers['libga']}`, `Python {vers['python']}`, `nanobind {vers['nanobind']}`, `numpy {vers['numpy']}`, `scipy {vers['scipy']}`, `optuna {vers['optuna']}`, `ortools {vers['ortools']}`, `torch {vers['torch']}`",
        "- **Fairness & Verification Contract**:",
        "  - Every continuous, constrained, and multi-objective solver is wrapped by an independent Python call counter (`wrapper_evals`) enforcing an exact evaluation cap. In Suite 3 (constrained), both physical evaluations (`wrapper_evals`) and unique coordinates (`unique_evals`) are recorded; SciPy's `NonlinearConstraint` shares an exact `(f(x), g(x))` coordinate cache so objective and constraint queries on the same `x` are never double-counted.",
        "  - Optuna `GPSampler` runs with `torch` + `greenlet` enabled; Optuna `TPESampler` uses `multivariate=True`; SciPy `dual_annealing` keeps default local search within the exact evaluation cap.",
        "  - OR-Tools Routing (Suite 5) uses **native C++ `RegisterTransitMatrix` / `RegisterUnaryTransitVector`** (zero Python callbacks during search) configured with `PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH` across **5 repeated timed runs per cell**, compared separately against 1-island `libga_tsp` and 3-island `libga_tsp_3isl`.",
        "  - Every returned witness (`best_x`, `best_g`, Pareto front `(X, F)`, TSP tour, VRPTW routes, Suite 6a full evaluation-sequence traces & warmed timing arrays, Suite 6b 8-run equal-work tours/stats/fingerprints, and Suite 6c sweep-line concurrency & token-lifecycle traces) is independently re-evaluated and validated in pure Python by `benchmarks/v8_1/report.py --check` (zero external dependencies, `-O`-safe).",
        "",
        "---",
        "",
        "## 2. Suite 1 — Low-Budget Surrogate / Bayesian Optimization (`100` Evaluations, 10 Seeds)",
        "",
        "Compares `libga` surrogate engines against Optuna `GPSampler` (PyTorch GP), Optuna `TPESampler` (multivariate), and SciPy `differential_evolution` at equal evaluation count (`100`) on synthetic fast-to-evaluate objectives. **Methodological note**: because the synthetic objectives evaluate in microseconds, the wall-clock ratios below primarily measure **optimizer / acquisition-step overhead** (relevant when evaluating fast physics kernels, learned surrogates, or sub-millisecond rollouts); on multi-second external simulations, end-to-end application speedup is bounded by the objective evaluation time itself while solution quality at fixed evaluation budget remains the primary metric.",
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
        "## 6. Suite 5 — Combinatorial Routing (`TSP` & `VRPTW`) vs Native-Matrix OR-Tools GLS (5 Runs Each)",
        "",
        "Pure-C++ GIL-released `libga.TspSolver` (5 seeds, 1-island and 3-island reported separately) and `libga.VrpTwSolver` (5 seeds) vs OR-Tools Routing using native C++ `RegisterTransitMatrix` + `RegisterUnaryTransitVector` configured with `FirstSolutionStrategy.PATH_CHEAPEST_ARC` + `LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH` (5 timed repetitions per cell) on exact datasets from `benchmarks/data/`. **Methodological note**: this comparison evaluates a specific standard OR-Tools Routing GLS baseline at sub-second budgets (`0.15–0.50 s`), not every OR-Tools metaheuristic, penalty tuning, CP-SAT model, or multi-minute regime.",
        "",
        "### 6a. Euclidean TSP (`EUC_2D` exact integer on TSPLIB; float64 on `final-uniform-300`)",
        "",
        "| Instance | Budget (s) | `libga_tsp` (1-isl) Med | `libga_tsp_3isl` Med | `ortools_gls` Med (5 runs) | 1-isl vs OR-Tools GLS | 3-isl vs OR-Tools GLS |",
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
        "| Instance | Budget (s) | `libga_vrptw` Feas | `libga_vrptw` Med Dist (Routes) | `ortools_vrptw` Feas | `ortools_vrptw` Med Dist (Routes) | `libga` vs OR-Tools GLS |",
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

    lines += [
        "",
        "### 6c. Cooperative Time-Budget Reactivity (`max(0, solve_ms - budget_ms)` Overshoot)",
        "",
        "| Suite | Solver | Runs | Median Overshoot (ms) | Max Overshoot (ms) |",
        "|---|---|---:|---:|---:|",
    ]
    for suite_lbl, rows_s5, solvers_s5 in (
        ("TSP", data["suite5_tsp"], ("libga_tsp", "libga_tsp_3isl", "ortools_gls")),
        ("VRPTW", data["suite5_vrptw"], ("libga_vrptw", "ortools_vrptw")),
    ):
        for sname in solvers_s5:
            ovs = [float(r["overshoot_ms"]) for r in rows_s5 if r["solver"] == sname]
            lines.append(
                f"| `{suite_lbl}` | `{sname}` | {len(ovs)} | {_med(ovs):.3f} | {max(ovs):.3f} |"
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
    sync_int = _med([r["integrated_count"] for r in sync_a])
    async_int = _med([r["integrated_count"] for r in async_a])
    gil_works = [r["work_consumed"] for r in gil["seq_runs"]]
    gil_children = [r["stats"]["children"] for r in gil["seq_runs"]]

    lines += [
        "",
        "---",
        "",
        "## 7. Suite 6 — Full Evaluation-Sequence Trajectory Parity, Equal-Work GIL Scaling & Sweep-Verified Async Python",
        "",
        f"### 7a. C++ Native vs Python Bindings Full Evaluation-Sequence Trajectory Parity & Warmed Timing (`{p_ls['warmup_reps']}` Warm-Up + `{p_ls['timed_reps']}` Timed Reps)",
        "",
        "Every evaluated point `x^{(k)}` and objective value `f(x^{(k)})` (`k = 0..N-1`) is recorded in an untimed pass and compared step-by-step between C++ and Python (`matched_trajectory_steps`, `max_coord_abs_diff`, `max_eval_score_abs_diff`, and full-sequence SHA-256). Timing medians and IQRs are measured separately in an uninstrumented pass with warm-up in both C++ and Python.",
        "",
        "| Workload | Matched Steps | Max abs(dx) | Max abs(dy) | C++ Score | Python Score | C++ Med (IQR) ms | Py Med (IQR) ms | Delta (µs/eval) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `LShade` (`ackley10`, s8601) | {p_ls['matched_trajectory_steps']}/{p_ls['evals']} | {p_ls['max_coord_abs_diff']:.2e} | {p_ls['max_eval_score_abs_diff']:.2e} | {p_ls['cpp_score']:.12f} | {p_ls['py_score']:.12f} | {p_ls['cpp_ms']:.2f} ({p_ls['cpp_iqr_ms']:.2f}) | {p_ls['py_ms']:.2f} ({p_ls['py_iqr_ms']:.2f}) | {p_ls['delta_us_per_eval']:+.2f} |",
        f"| `BayesOpt` (`hartmann6`, s8601) | {p_bo['matched_trajectory_steps']}/{p_bo['evals']} | {p_bo['max_coord_abs_diff']:.2e} | {p_bo['max_eval_score_abs_diff']:.2e} | {p_bo['cpp_score']:.12f} | {p_bo['py_score']:.12f} | {p_bo['cpp_ms']:.2f} ({p_bo['cpp_iqr_ms']:.2f}) | {p_bo['py_ms']:.2f} ({p_bo['py_iqr_ms']:.2f}) | {p_bo['delta_us_per_eval']:+.2f} |",
        "",
        "### 7b. Witness-Verified Equal-Work GIL Release Scaling (4 × `TspSolver(a280, Budget(10,000,000))`)",
        "",
        f"- **Hardware Concurrency Context**: `{gil['num_threads']}` Python solver threads on `{gil['logical_cpus']}` logical CPUs (hardware ceiling `{gil['hardware_concurrency_ceiling']}x`)",
        f"- **4 Sequential Fixed-Work Solvers**: `{gil['seq_4x_ms']:.1f} ms` (independently verified `a280` `EUC_2D` tour scores `{gil['seq_scores']}`, `Budget.work` `{gil_works}`, children `{gil_children}`)",
        f"- **4 Parallel Python Threads (GIL released, bit-identical `Budget.work`, `Stats`, 280-city tours & final-state SHA-256 across all 4 pairs)**: `{gil['par_4x_ms']:.1f} ms` -> **`{gil['wallclock_speedup']:.2f}x` equal-work speedup** (`{gil['hardware_parallel_efficiency']*100.0:.1f}%` of `{gil['hardware_concurrency_ceiling']}`-CPU ceiling)",
        "",
        "### 7c. Sweep-Line Verified Python `ThreadPoolExecutor` Sync vs Async Token `BatchBayesOpt` (PRNG 25% Slow 1 ms / 20 ms, `q=4`, 120 ms, 5 Seeds)",
        "",
        "Verified via pure-Python temporal sweep-line (`max_active_workers <= 4`, `max_in_flight <= 4`, `max(commit_ms) <= elapsed_ms`, unclamped `[0, 120 ms]` & full-drain utilization, and exact `ProposalToken` / `try_tell()` completed vs accepted vs model-integrated accounting).",
        "",
        "| Mode | Med Completed <= T | Med Integrated in GP | Peak Workers | Med Admissible Score | Med [0,T] Util | Throughput vs Sync |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `sync_pool` (`ask` + `tell_batch`) | {sync_done:.1f} | {sync_int:.1f} | {max(r['max_active_workers'] for r in sync_a)}/4 | {_med([r['admissible_best_score'] for r in sync_a]):.4f} | {_med([r['window_util'] for r in sync_a])*100.0:.1f}% | - |",
        f"| `async_tokens` (`ask_async` + `try_tell`) | {async_done:.1f} | {async_int:.1f} | {max(r['max_active_workers'] for r in async_a)}/4 | {_med([r['admissible_best_score'] for r in async_a]):.4f} | {_med([r['window_util'] for r in async_a])*100.0:.1f}% | **{async_done / max(1e-9, sync_done):.2f}x** |",
        "",
        "---",
        "",
        "## 8. Scope & Limitations",
        "",
        "- **Opt-in packaging & cryptographic binary provenance**: `pyproject.toml` + `python/CMakeLists.txt` build the `_libga` nanobind extension without modifying the pure header-only C++17 `CMakeLists.txt` or `include/` headers, and bake exact SHA-256 digests of `include/` and `pyproject.toml + python/` into `_libga` (`__build_info__` and `.rodata` `LIBGA_V8_1_SOURCE_STAMP`).",
        "- **Safety, alignment & concurrency contracts**: all callback and returned NumPy arrays are freshly owned (`nb::capsule`); input buffers across all 4 conversion paths (`1D/2D float64`, `unsigned/signed int32`) enforce `C_CONTIGUOUS + ALIGNED` normalization and untyped `std::memcpy` (100% UBSan-clean even on C-contiguous unaligned byte views); Python sequences validate initial elements strictly before `np.asarray()` coercion (rejecting heterogeneous `bool` / `numpy.bool_` mixes); Python `int`, `IntEnum`, NumPy integer scalars, 0D NumPy integer arrays, and `__index__` objects share unified exact 64-bit integer conversion with pre-float domain checks (preserving integers `> 2^53` in MaxSAT); all mutable configuration objects (`def_rw`) are copied by value under the GIL on entry before any GIL release; per-instance & per-`Budget` fail-fast exclusivity guards and cyclic GC `tp_traverse`/`tp_clear` protect runtime lifecycle.",
        "- **Methodological scope**: Suite 1 wall-clock speedups vs Optuna `GPSampler` characterize optimizer/surrogate overhead on fast synthetic functions (`100` evals) rather than total wall-clock speedup on multi-second external black-box simulations; Suite 5 characterizes performance against native-matrix OR-Tools `PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH` at `0.15–0.50 s` budgets rather than all OR-Tools solvers or long-horizon runs; all numbers reflect the exact hardware platform and package versions recorded in Section 1.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Libga V8.1 Python bindings benchmark & verifier")
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--run", action="store_true", help="Build sdist->wheel, run full benchmark, and write results.json + REPORT-V8-1.md")
    ap.add_argument("--check", action="store_true", help="Verify results.json independently (pure stdlib, -O-safe)")
    ap.add_argument("--check-md", action="store_true", help="Verify docs/REPORT-V8-1.md matches rendered results.json")
    ap.add_argument("--verify-installed-ext", action="store_true", help="Also verify installed libga._libga binary matches results.json provenance")
    args = ap.parse_args()

    repo = args.repo.resolve()
    res_path = repo / "benchmarks/v8_1/results.json"
    md_path = repo / "docs/REPORT-V8-1.md"

    if args.run:
        with tempfile.TemporaryDirectory(prefix="libga-v81-install-") as target:
            try:
                data = _run_all_suites(repo, Path(target))
                verify_results(data, repo, verify_installed_ext=True)
            finally:
                if target in sys.path:
                    sys.path.remove(target)
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        md_text = render_markdown(data)
        md_path.write_text(md_text)
        print(f"OK: wrote {res_path} and {md_path} (all checks passed).")
        return

    if args.check or args.check_md:
        require(res_path.is_file(), f"missing {res_path}")
        data = json.loads(res_path.read_text())
        verify_results(data, repo, verify_installed_ext=args.verify_installed_ext)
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
