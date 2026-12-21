"""Run from a fresh directory with the matching checkout’s wheel installed."""

import gzip, json, os, sys
from multiprocessing import Pool
import numpy as np
import libga, pymoo
from pymoo.problems import get_problem
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.optimize import minimize
from pymoo.core.problem import ElementwiseProblem
from pymoo.util.nds.non_dominated_sorting import find_non_dominated
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.util.ref_dirs import get_reference_directions


class Stop(Exception):
    pass


SEEDS = range(1001, 1041)
CASES = [(f, d) for d in (8, 12, 20, 30) for f in ("dtlz1", "dtlz3")]
CONTROLS = [(f, 12) for f in ("dtlz2", "dtlz4", "wfg4", "wfg9", "link1", "link3")]
METHODS = ["compact", "mixed", "sbx", "p21", "p6", "p91"]
DIRECTIONS = get_reference_directions("das-dennis", 3, n_partitions=30)


def evaluate(job):
    problem, dim, seed = job
    zdt = problem.startswith("zdt")
    name, _, periods = problem.partition("_periods")
    methods = METHODS
    if zdt:
        methods = ["compact", "mixed", "sbx", "p20", "p6"]
    elif periods:
        methods = ["compact", "mixed", "p21", "p6"]
    budgets = [100, 200, 500]
    if (problem, dim) in CASES or zdt:
        budgets.append(1000)

    link = name.startswith("link")
    wfg = problem.startswith("wfg")
    name = name.replace("link", "dtlz")
    p = (
        get_problem(name, n_var=dim)
        if zdt
        else get_problem(name, n_var=dim, n_obj=3, **({"k": 4} if wfg else {}))
    )
    if periods:
        # Only change the cosine frequency in the DTLZ distance term.
        def g1(x):
            z = x - 0.5
            return 100 * (
                p.k + np.sum(z**2 - np.cos(2 * int(periods) * np.pi * z), axis=1)
            )

        p.g1 = g1
    lo, hi = p.xl, p.xu
    if zdt:
        pf = p.pareto_front()
        ref = np.full(2, 1.1)
    elif wfg:
        # Analytic concave front in objective space.
        scale = np.array([2.0, 4.0, 6.0])
        pf = DIRECTIONS / np.linalg.norm(DIRECTIONS, axis=1)[:, None] * scale
        ref = 1.1 * scale
    else:
        pf = p.pareto_front(DIRECTIONS.copy())
        ref = np.full(3, 0.55 if name == "dtlz1" else 1.1)
    limit = max(budgets)
    out = []

    def f(x):
        if len(F) >= limit:
            raise Stop
        z = np.clip(np.asarray(x, float), lo, hi)
        if link:
            # A tail optimum dependent on the first position coordinate.
            # Monotone map [0,1] -> [0,1], fixing the entire attainable objective set.
            t = 0.25 + 0.5 * z[0]
            u = z[2:]
            z[2:] = np.where(u <= t, 0.5 * u / t, 0.5 + 0.5 * (u - t) / (1 - t))
        y = p.evaluate(z[None, :]).reshape(p.n_obj)
        F.append(y)
        return y.tolist()

    class Wrapped(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=dim, n_obj=p.n_obj, xl=lo, xu=hi)

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = f(x)

    for method in methods:
        F = []
        if method.startswith("p"):
            parts, neigh = {
                "p20": (19, 5),
                "p6": (2, 4),
                "p21": (5, 5),
                "p91": (12, 10),
            }[method]
            if zdt:
                parts = int(method[1:]) - 1
            alg = MOEAD(
                get_reference_directions("das-dennis", p.n_obj, n_partitions=parts),
                n_neighbors=neigh,
            )
            try:
                minimize(Wrapped(), alg, ("n_eval", limit), seed=seed, verbose=False)
            except Stop:
                pass
        else:
            cfg = (
                libga.SurrogateMoeadConfig.compact_sbx()
                if method == "compact"
                else libga.SurrogateMoeadConfig()
            )
            if method == "sbx":
                cfg.variation = libga.MoeadVariation.sbx
            libga.SurrogateMoeaD(
                f, lo, hi, num_objectives=p.n_obj, seed=seed, config=cfg
            ).run(libga.Budget(limit))
        A = np.asarray(F)
        if A.shape != (limit, p.n_obj) or not np.isfinite(A).all():
            raise ValueError(job)
        for b in budgets:
            U = np.unique(A[:b], axis=0)
            nd = U[find_non_dominated(U)]
            out.append(
                dict(
                    problem=problem,
                    dim=dim,
                    seed=seed,
                    solver=method,
                    budget=b,
                    igd=float(IGDPlus(pf)(nd)),
                    hv=float(HV(ref_point=ref)(nd)),
                    front=len(nd),
                    unique=len(U),
                )
            )
    return out


if __name__ == "__main__":
    meta = dict(
        libga=libga.__build_info__,
        pymoo=pymoo.__version__,
        numpy=np.__version__,
        python=sys.version,
    )
    frequency = [(f"dtlz{i}_periods{k}", 12) for i in (1, 3) for k in (5, 20)]
    cells = CASES + CONTROLS + frequency + [("zdt4", 10), ("zdt6", 10)]
    jobs = [(*cell, seed) for seed in SEEDS for cell in cells]
    with Pool(int(os.environ.get("WORKERS", 8))) as pool, gzip.open(
        sys.argv[1], "xt"
    ) as fh:
        print(json.dumps(meta), file=fh)
        for rows in pool.imap_unordered(evaluate, jobs):
            for r in rows:
                print(json.dumps(r), file=fh)
            fh.flush()
