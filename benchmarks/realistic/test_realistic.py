"""Protocol tests, run with the installed bindings and NumPy."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import analyze
import run


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "campaign.jsonl"
        self.header = run.provenance()
        self.header["libga_build"] = {"headers_digest": "a"}
        self.row = dict(track="tsp", problem="tiny", n=4, budget=1, seed=1,
                        solver="libga_tsp", score=10, gap_pct=0.0, wall_s=1.0, target_wall_s=1.0)

    def load(self, *rows):
        self.path.write_text("\n".join(map(json.dumps, rows)))
        return analyze.load([self.path])[0]

    def test_resume_and_provenance(self):
        sink = run.Sink(self.path)
        sink.write(self.header)
        sink.write(self.row)
        resumed = run.Sink(self.path)
        resumed.write(dict(self.header, time="later"))
        self.assertTrue(resumed.has("tsp", "tiny", 1, "libga_tsp", 1))
        with self.assertRaises(ValueError):
            resumed.write(self.row)
        other = dict(self.header, libga_build={"headers_digest": "b"})
        with self.assertRaises(ValueError):
            resumed.write(other)
        with self.assertRaises(ValueError):
            self.load(self.header, self.row, other)

    def test_reject_invalid_campaigns(self):
        for rows in [(self.row,), (self.header, self.row, self.row),
                     (self.header, self.row, dict(self.row, solver="lkh3", seed=2)),
                     (self.header, dict(self.row, score=float("nan"))),
                     (self.header, dict(self.row, track="cons", budget=150, evaluations=149))]:
            with self.assertRaises(ValueError):
                self.load(*rows)
        with self.assertRaises(ValueError):
            analyze.section_routing([self.row], "tsp", "libga_tsp", "lkh3", "optimum", [])

    def test_no_tour(self):
        other = dict(self.row, solver="lkh3", score=None, gap_pct=None, no_tour=True)
        rows = self.load(self.header, self.row, other)
        out = []
        analyze.section_routing(rows, "tsp", "libga_tsp", "lkh3", "optimum", out)
        self.assertIn("1/0/0 | 1 | 1", "\n".join(out))

    def test_wall_target_and_tour(self):
        with self.assertRaises(ValueError):
            analyze.section_routing([self.row, dict(self.row, solver="lkh3", wall_s=2.0)],
                                    "tsp", "libga_tsp", "lkh3", "optimum", [])
        with self.assertRaises(ValueError):
            run.tour_length_euc2d(run.np.zeros((3, 2)), [0, 1, 1])

    def test_distinct_budget(self):
        # Real callbacks and repeated points must still give the full evaluation budget.
        sink = run.Sink(self.path)
        sink.write(self.header)
        with patch.dict(run.CONS, {"spring": run.CONS["spring"]}, clear=True):
            run.run_cons(sink, [1], ["libga_cbo", "libga_clshade"])
        rows, _ = analyze.load([self.path])
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["evaluations"], run.CONS_BUDGET)
            self.assertGreaterEqual(row["calls"], row["evaluations"])

    def test_mac_reference(self):
        root = Path(__file__).parent
        rows, _ = analyze.load([root / "results.jsonl"])
        self.assertEqual(len(rows), 1073)
        self.assertEqual(sum(r["solver"] == "pyvrp_ils" for r in rows), 60)
        self.assertEqual(sum(r["solver"] == "lkh3" for r in rows), 79)
        rows, _ = analyze.load([root / "results-v9.1.jsonl"])
        self.assertEqual(len(rows), 1353)
        self.assertEqual(sum(r["solver"] == "pyvrp_ils" for r in rows), 60)
        self.assertEqual(sum(r["solver"] == "hgs_cvrp" for r in rows), 60)
        self.assertEqual(sum(r["solver"] == "lkh3" for r in rows), 79)


if __name__ == "__main__":
    unittest.main()
