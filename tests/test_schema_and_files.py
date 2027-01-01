"""Schema, dependency parity, and static integrity tests for Astro-AI."""

from __future__ import annotations

import csv
import json
import py_compile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_COLUMNS = {
    "case",
    "stage",
    "severity",
    "activity",
    "hr",
    "spo2",
    "rr",
    "hrv",
    "skin_temp",
    "co2_mmhg",
    "o2_pct",
    "pressure_kpa",
    "dose_rate_usv_h",
    "cumulative_msv",
}


class AstroHealthIntegrityTests(unittest.TestCase):
    def test_csv_datasets_have_required_schema(self) -> None:
        for name in ("case01.csv", "test.csv"):
            path = ROOT / name
            self.assertTrue(path.exists(), f"Missing dataset: {name}")
            with path.open(encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                headers = set(reader.fieldnames or [])
                self.assertTrue(
                    REQUIRED_COLUMNS.issubset(headers),
                    f"{name} missing columns: {REQUIRED_COLUMNS - headers}",
                )
                first_row = next(reader, None)
                self.assertIsNotNone(first_row, f"{name} is empty")

    def test_records_json_valid(self) -> None:
        data = json.loads((ROOT / "astronaut_health_800_records.json").read_text(encoding="utf-8"))
        self.assertIsInstance(data, (list, dict))
        self.assertGreater(len(data), 0)

    def test_requirements_include_api_dependencies(self) -> None:
        root_reqs = {
            line.strip().lower()
            for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for pkg in ("flask", "flask-cors", "numpy", "pandas", "scikit-learn", "joblib"):
            self.assertIn(pkg, root_reqs, f"requirements.txt missing {pkg}")

    def test_python_sources_compile(self) -> None:
        for py_file in ("astro_ai.py", "app.py", "streamlit_app.py", "deploy/app.py", "deploy/astro_ai.py"):
            path = ROOT / py_file
            self.assertTrue(path.exists(), f"Missing {py_file}")
            py_compile.compile(str(path), doraise=True)

    def test_missing_model_artifact_documented(self) -> None:
        # The trained joblib artifact is intentionally excluded from git; users regenerate via:
        #   python astro_ai.py train
        self.assertFalse((ROOT / "health_model.joblib").exists())


if __name__ == "__main__":
    unittest.main()
