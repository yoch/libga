"""Exercise archived result readers without building libga or installing other solvers."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from ab_report import report
from hard_cmp import compare


class Comparisons(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def write(self, name, *rows):
        path = self.path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def test_published_runs(self):
        root = Path(__file__).parent / "linux"
        with redirect_stdout(StringIO()):
            for name in ("serial", "recheck"):
                report(root / f"{name}.jsonl")
            compare(["main,final", root / "base-cons.jsonl", root / "new-cons.jsonl"], True)
            compare(["main,final", root / "hardold.jsonl", root / "hardnew.jsonl"])

        def fixed(name):
            rows = list(map(json.loads, (root / name).read_text().splitlines()))
            self.assertEqual(len(rows), 569)
            trials = {(r["track"], r["problem"], r["solver"], r["seed"]): r for r in rows
                      if "budget_evals" in r}
            self.assertEqual(len(trials), 443)
            return trials

        main, final = fixed("hardold.jsonl"), fixed("hardnew.jsonl")
        self.assertEqual(main.keys(), final.keys())
        for key, row in main.items():
            self.assertEqual(row["budget_evals"], final[key]["evals"])
            if row["solver"] != "ConstrainedBayesOpt":
                for field in ("score", "feasible", "hypervolume", "anytime"):
                    self.assertEqual(row.get(field), final[key].get(field), (key, field))

    def test_routing(self):
        a = dict(kind="tsp", variant="main", inst="x", sec=1, seed=1, gap_pct=0.2)
        b = dict(a, variant="v9", gap_pct=0.1)
        for extra in [a, dict(b, seed=2), dict(b, error="failure"), dict(b, seed=2, headers_digest="changed")]:
            with self.assertRaises(ValueError), redirect_stdout(StringIO()):
                report(self.write("ab", a, b, extra))
        out = StringIO()
        with redirect_stdout(out):
            report(self.write("ab", a, b))
        self.assertIn("1/0/0", out.getvalue())

    def test_constrained(self):
        a = dict(track="cons", solver="libga_cbo", problem="beam", budget=150,
                 seed=1, evaluations=150, feasible=False, score=None)
        path = self.write("a", a)
        b = dict(a, feasible=True, score=2.0)
        for rows in [(b, b), (dict(b, seed=2),), (dict(b, evaluations=149),)]:
            with self.assertRaises(ValueError), redirect_stdout(StringIO()):
                compare(["main,v9", path, self.write("b", *rows)], True)
        out = StringIO()
        with redirect_stdout(out):
            compare(["main,v9", path, self.write("b", b)], True)
        self.assertIn("1/0/0", out.getvalue())


if __name__ == "__main__":
    unittest.main()
