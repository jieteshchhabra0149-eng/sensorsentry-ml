"""Regression tests for reproduction output isolation, not modeling."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmark import run
from render_results import read_report, render

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "results"
FROZEN_HASHES = {
    "metrics.json": "4adcf43140f860a58284987c4f7dc50d790ffd78dd2fe32e2052b95f259a25a1",
    "diagnostic_transfer.png": "6a6622191ac06d3658a65d8eefc8ae9797677a9956770fbaa8733dfcc40d0b67",
}
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

class ReproductionTests(unittest.TestCase):
    def test_frozen_artifacts_and_protocol_are_unchanged(self):
        self.assertFalse((FROZEN / "sensor_hgb.joblib").exists())
        self.assertEqual({name: digest(FROZEN/name) for name in FROZEN_HASHES}, FROZEN_HASHES)
        self.assertEqual(digest(ROOT/"PROTOCOL.md"), "68350c9ae64787699f1875e5fb7af6d07f2831ec6d1a4909436be006d0a65749")

    def test_existing_directory_refused_before_source_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            previous = out/"metrics.json"
            previous.write_text("prior output")
            with patch("benchmark.load_data") as load:
                with self.assertRaisesRegex(FileExistsError, "fresh path"):
                    run(None, out)
                load.assert_not_called()
            self.assertEqual(previous.read_text(), "prior output")

    def test_cli_default_refuses_existing_reproduced_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            out = d/"reproduced"
            out.mkdir()
            (out/"sentinel").write_text("keep")
            r = subprocess.run([sys.executable,str(ROOT/"benchmark.py"),"--archive","not-present.zip"],
                               cwd=d,capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)
            self.assertIn("Output directory already exists: reproduced",r.stderr)
            self.assertEqual((out/"sentinel").read_text(),"keep")

    def test_explicit_historical_output_refused_without_modification(self):
        with patch("benchmark.load_data") as load:
            with self.assertRaises(FileExistsError):
                run(None, FROZEN)
            load.assert_not_called()

    def test_render_cli_selected_existing_report_to_fresh_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            copy = d/"selected"
            copy.mkdir()
            (copy/"metrics.json").write_bytes((FROZEN/"metrics.json").read_bytes())
            r = subprocess.run([sys.executable,str(ROOT/"render_results.py"),
                               "--results",str(copy)],cwd=d,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            p = copy/"diagnostic_transfer.png"
            self.assertEqual(p.read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
            self.assertEqual(digest(copy/"metrics.json"),FROZEN_HASHES["metrics.json"])
            self.assertEqual(digest(FROZEN/"diagnostic_transfer.png"),FROZEN_HASHES["diagnostic_transfer.png"])

    def test_renderer_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"picture.png"
            out.write_bytes(b"original")
            with self.assertRaisesRegex(FileExistsError,"fresh path"):
                render(FROZEN,out)
            self.assertEqual(out.read_bytes(),b"original")

    def test_report_validation_rejects_mutated_metadata_and_bad_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for field, value in [("protocol_sha256","wrong"),("source_archive_sha256","wrong"),
                                  ("f1",float("nan")),("f1",1.1),("f1",True),
                                  ("false_alerts_per_144_negative",-1)]:
                with self.subTest(field=field,value=value):
                    report=json.loads((FROZEN/"metrics.json").read_text())
                    if field.endswith("sha256"): report[field]=value
                    else: report["validation"]["robust_mad"][field]=value
                    (d/"metrics.json").write_text(json.dumps(report))
                    with self.assertRaises(ValueError):
                        render(d)
                    self.assertFalse((d/"diagnostic_transfer.png").exists())

if __name__=="__main__": unittest.main()
