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
