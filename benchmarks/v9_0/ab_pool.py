"""Equal-time A/B runner for libga builds on TSPLIB/CVRPLIB instances.

ab_pool.py OUT.jsonl WORKERS variant=PYTHONPATH ... -- kind:instance:seconds ...
  kind is tsp or cvrp; an empty PYTHONPATH means the libga installed in the interpreter.
  Seeds come from the SEEDS environment variable (default 1,2,3,4,5).
Jobs are interleaved over variants so every variant sees the same machine load. Each run gets
`seconds` of wall time including problem construction. Resumes from OUT.jsonl."""
import itertools, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out, workers = sys.argv[1], int(sys.argv[2])
i = sys.argv.index("--")
variants = dict(a.split("=", 1) for a in sys.argv[3:i])
specs = [s.split(":") for s in sys.argv[i + 1:]]
seeds = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5").split(",")]
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.environ.get("LIBGA_REALISTIC_DIR", os.path.join(HERE, "..", "realistic"))  # benchmarks/realistic (run.py)
DATA = os.environ["LIBGA_DATA_DIR"]  # directory holding tsplib/ and cvrplib/ (see benchmarks/realistic/fetch_instances.py)
PY = os.environ.get("LIBGA_PYTHON", sys.executable)  # interpreter with numpy; each variant's libga comes from its PYTHONPATH
# Check the actual import, including fallback to a system installation.
digests = {v: subprocess.check_output(
    [PY, "-c", "import libga; print(libga.__headers_digest__)"],
    env=dict(os.environ, PYTHONPATH=path), text=True).strip()
    for v, path in variants.items()}
if len(set(digests.values())) != len(variants):
    raise ValueError("two variants use identical libga headers")
done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l)
        key = r["variant"], r["kind"], r["inst"], r["seed"], r["sec"]
        if r["variant"] in variants and r.get("headers_digest") != digests[r["variant"]]:
            raise ValueError(f"stale build for {key}")
        if "error" in r or key in done:
            raise ValueError(f"invalid prior run {key}")
        done.add(key)
jobs = [(v, k, n, s, float(t)) for (k, n, t), s, v in itertools.product(specs, seeds, variants)
        if (v, k, n, s, float(t)) not in done]
def go(j):
    v, k, n, s, t = j
    env = dict(os.environ, PYTHONPATH=variants[v], OMP_NUM_THREADS="1")
    p = subprocess.run([PY, os.path.join(HERE, "ab_one.py"), BENCH, DATA, k, n, str(s), str(t)],
                       env=env, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{j}: {p.stderr[-2000:]}")
    r = json.loads(p.stdout.strip().splitlines()[-1])
    if r["headers_digest"] != digests[v]:
        raise ValueError(f"unexpected build for {j}")
    r["variant"] = v
    return r
with ThreadPoolExecutor(workers) as ex, open(out, "a") as f:
    for r in ex.map(go, jobs):
        f.write(json.dumps(r) + "\n"); f.flush()
        print(r.get("variant"), r.get("inst"), r.get("seed"), r["gap_pct"], flush=True)
