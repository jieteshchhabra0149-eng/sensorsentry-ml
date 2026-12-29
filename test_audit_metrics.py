"""Use only the historical aggregate fixture and hand-mutated copies."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from audit_metrics import check_aggregates, reject_duplicate_keys

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "results/metrics.json"


class AggregateAuditTests(unittest.TestCase):
    def setUp(self):
        self.r = json.loads(REPORT.read_text())

    def reject(self, path, value, message):
        r = copy.deepcopy(self.r)
        current = r
        for part in path[:-1]:
            current = current[part]
        current[path[-1]] = value
        with self.assertRaisesRegex(ValueError, message):
            check_aggregates(r)

    def test_reconstruct_counts(self):
        results = check_aggregates(self.r)
        self.assertEqual(results["validation"]["cross_sensor_hgb"], {"tp": 405, "fp": 53, "fn": 327, "tn": 3144, "detected_events": 39})
        self.assertEqual(results["test"]["robust_mad"], {"tp": 217, "fp": 268, "fn": 515, "tn": 2929, "detected_events": 36})
        self.assertEqual(results["test"]["cross_sensor_hgb"], {"tp": 367, "fp": 994, "fn": 365, "tn": 2203, "detected_events": 35})

    def test_partition_rows(self):
        self.reject(["data","test","rows"], 3948, "test.rows")

    def test_discontinuous_partition(self):
        self.reject(["data","test","first_timestamp"], "2016-04-30 08:10:00", "duration")

    def test_shifted_whole_partition(self):
        self.r["data"]["test"]["first_timestamp"] = "2016-04-30 08:10:00"
        self.r["data"]["test"]["last_timestamp"] = "2016-05-27 17:50:00"
        with self.assertRaisesRegex(ValueError, "continuity"):
            check_aggregates(self.r)

    def test_evaluated_count(self):
        self.reject(["evaluated_rows","test"], 3928, "test.evaluated")

    def test_injected_rows(self):
        self.reject(["injected_positive_rows","test"], 733, "test.positives")

    def test_false_count_boolean(self):
        self.reject(["test","robust_mad","false_alerts"], True, "false_alerts")

    def test_point_recall_fractional_count(self):
        self.reject(["test","robust_mad","by_type","step","point_recall"], .345, "point_recall")

    def test_event_detection_consistency(self):
        self.reject(["test","robust_mad","by_type","stuck","point_recall"], 1.0, "detected_points")

    def test_event_recall(self):
        self.reject(["validation","robust_mad","event_recall"], .8, "event_recall")

    def test_precision(self):
        self.reject(["test","cross_sensor_hgb","precision"], .99, "precision")

    def test_recall(self):
        self.reject(["test","cross_sensor_hgb","recall"], .99, "recall")

    def test_f1(self):
        self.reject(["test","cross_sensor_hgb","f1"], .99, "f1")

    def test_normalized_false_alerts(self):
        self.reject(["test","cross_sensor_hgb","false_alerts_per_144_negative"], 1, "normalized_false_alerts")

    def test_nonfinite_ap(self):
        self.reject(["test","cross_sensor_hgb","average_precision"], float("nan"), "average_precision")

    def test_delay_grid(self):
        self.reject(["test","cross_sensor_hgb","median_detected_delay_minutes"], 5, "delay_grid")

    def test_missing_fault_types(self):
        self.r["test"]["robust_mad"]["by_type"].pop("spike")
        with self.assertRaisesRegex(ValueError, "fault_types"):
            check_aggregates(self.r)

    def test_duplicate_keys(self):
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            json.loads('{"a":1,"a":2}', object_pairs_hook=reject_duplicate_keys)

    def test_cli_read_only_and_reject_bad_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            raw = REPORT.read_bytes()
            path.write_bytes(raw)
            args = [sys.executable, str(ROOT / "audit_metrics.py"), "--report", str(path)]
            good = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertIn("Aggregate consistency passed", good.stdout)
            self.assertEqual(path.read_bytes(), raw)
            self.r["test"]["robust_mad"]["false_alerts"] = 0
            path.write_text(json.dumps(self.r))
            bad = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Aggregate audit failed", bad.stderr)

if __name__ == "__main__":
    unittest.main()
