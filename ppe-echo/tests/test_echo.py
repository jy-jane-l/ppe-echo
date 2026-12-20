import csv
import json
import tempfile
import unittest
from pathlib import Path

from ppe_echo.demo import frames, worker
from ppe_echo.engine import Engine, load_config
from ppe_echo.model import Detection, associate
from ppe_echo.report import write_report

ROOT = Path(__file__).resolve().parents[1]


def engine():
    return Engine(load_config(ROOT / "configs" / "zones.json"))


class EchoTests(unittest.TestCase):
    def test_demo(self):
        e = engine()
        for t, ds in frames():
            e.step(t, ds)
        r = e.finish()
        self.assertEqual(r["frames"], 37)
        self.assertEqual(r["episode_count"], 2)
        self.assertEqual(r["observations"], {"positive": 141, "violation": 21, "unknown": 8})
        self.assertEqual([v["first_violation_s"] for v in r["episodes"]], [2.0, 10.0])
        self.assertEqual([v["confirmed_at_s"] for v in r["episodes"]], [4.0, 12.0])
        self.assertTrue(all(v["closure_reason"] == "positive_recovery" for v in r["episodes"]))

    def test_missing_detections_are_unknown(self):
        e = engine()
        for i in range(12):
            e.step(i * .5, worker(1, .67, helmet=None))
        r = e.finish()
        self.assertEqual(r["episode_count"], 0)
        self.assertEqual(r["observations"]["unknown"], 12)

    def test_single_glitch_does_not_alert(self):
        e = engine()
        for i in range(12):
            e.step(i * .5, worker(1, .67, helmet="no_hardhat" if i == 2 else "hardhat"))
        self.assertEqual(e.finish()["episode_count"], 0)

    def test_ambiguous_overlapping_people(self):
        first = worker(1, .60, helmet=None)
        second = worker(2, .60, helmet="no_hardhat")
        r = associate(first + second)
        self.assertEqual(r[1][1]["hardhat"].label, "unknown")
        self.assertEqual(r[2][1]["hardhat"].label, "unknown")

    def test_conflicting_labels(self):
        ds = worker(1, .65) + [Detection("no_hardhat", .99, (.59, .15, .71, .24))]
        self.assertEqual(associate(ds)[1][1]["hardhat"].label, "unknown")

    def test_low_confidence_is_not_evidence(self):
        ds = worker(1, .65, helmet=None) + [Detection("no_hardhat", .30, (.59, .15, .71, .24))]
        self.assertEqual(associate(ds)[1][1]["hardhat"].label, "unknown")

    def test_gloves_not_required_on_walkway(self):
        e = engine()
        for i in range(12):
            e.step(i*.5, worker(1, .25, gloves="no_gloves"))
        self.assertEqual(e.finish()["episode_count"], 0)

    def test_gap_resets_candidate(self):
        e = engine()
        for t in [0, .5, 1, 10, 10.5, 11]:
            e.step(t, worker(1, .65, helmet="no_hardhat"))
        self.assertEqual(e.finish()["episode_count"], 0)

    def test_unknown_closes_without_claiming_recovery(self):
        e = engine()
        for i in range(13):
            t = i * .5
            e.step(t, worker(1, .65, helmet="no_hardhat" if t < 3 else None))
        r = e.finish()
        self.assertEqual(r["episode_count"], 1)
        self.assertEqual(r["episodes"][0]["closure_reason"], "evidence_lost")
        self.assertEqual(r["episodes"][0]["last_violation_s"], 2.5)

    def test_zone_exit(self):
        e = engine()
        for i in range(8):
            e.step(i*.5, worker(1, .65 if i < 6 else .25, helmet="no_hardhat"))
        r = e.finish()
        self.assertEqual(r["episode_count"], 1)
        self.assertEqual(r["episodes"][0]["closure_reason"], "zone_exit")

    def test_open_episode_closes_on_sample_gap(self):
        e = engine()
        for i in range(6):
            e.step(i*.5, worker(1, .65, helmet="no_hardhat"))
        e.step(10, worker(1, .65))
        self.assertEqual(e.finish()["episodes"][0]["closure_reason"], "sample_gap")

    def test_timestamp_validation(self):
        e = engine()
        e.step(1, [])
        with self.assertRaises(ValueError):
            e.step(1, [])
        with self.assertRaises(ValueError):
            e.step(float("nan"), [])

    def test_no_frames(self):
        r = engine().finish()
        self.assertIsNone(r["unknown_share"])
        self.assertEqual(r["episode_count"], 0)

    def test_reports(self):
        e = engine()
        for t, ds in frames():
            e.step(t, ds)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_report(e.finish(), directory, synthetic=True)
            r = json.loads((directory / "summary.json").read_text())
            self.assertEqual(r["source_type"], "synthetic_demo")
            with (directory / "episodes.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            self.assertIn("SYNTHETIC DEMO", (directory / "report.html").read_text())


if __name__ == "__main__":
    unittest.main()
