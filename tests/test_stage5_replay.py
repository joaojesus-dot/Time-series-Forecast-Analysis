import csv
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from python_scripts.orchestrator import main


class Stage5ReplayTests(TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.data = root / "data"
        self.output = root / "outputs"
        self.source = self.data / "chinese_boiler_dataset/derived/subset_B_1min.csv"
        self.stage = self.output / "chinese_boiler_dataset/current/stage_5_replay"
        self.args = ["orchestrator", "--replay", "--data-dir", str(self.data), "--output-dir", str(self.output)]

    def write_readings(self, rows: str) -> None:
        self.source.parent.mkdir(parents=True, exist_ok=True)
        self.source.write_text("date,TE_8313B.AV_0#\n" + rows, encoding="utf-8")

    def read_rows(self, name: str) -> list[dict[str, str]]:
        with (self.stage / name).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_stage_replays_only_available_readings_and_writes_provenance(self) -> None:
        rows = (
            "2022-01-01T05:00:54,10\n"
            "2022-01-01T05:02:54,12\n"
            "2022-01-01T05:03:54,13\n"
            "2022-01-01T05:04:54,14\n"
            "2022-01-01T05:05:54,15\n"
        )
        self.write_readings(rows)
        with patch("sys.argv", self.args), patch("python_scripts.orchestrator.load_forecasting_config") as forecasting:
            self.assertEqual(main(), 0)
            forecasting.assert_not_called()

        first = self.read_rows("forecasts.csv")[0]
        self.assertEqual(first, {
            "issued_at": "2022-01-01T05:00:54", "target_at": "2022-01-01T05:03:54", "forecast_c": "10.0",
        })
        trace = self.read_rows("replay.csv")
        self.assertEqual(trace[1]["status"], "missing_observation")
        self.assertEqual(trace[3]["residual_c"], "3.0")
        self.assertEqual(trace[4]["status"], "missing_forecast")
        self.assertEqual(trace[4]["residual_c"], "")

        manifest = json.loads((self.stage / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["coverage"], 2 / 3)
        self.assertEqual(manifest["mae_c"], 3.0)
        self.assertEqual(manifest["timestamp_basis"], "source wall time (timezone unspecified)")
        self.assertEqual(manifest["input_sha256"], sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(set(manifest["artifacts_sha256"]), {"forecasts.csv", "replay.csv", "report.md"})
        for name, checksum in manifest["artifacts_sha256"].items():
            self.assertEqual(sha256((self.stage / name).read_bytes()).hexdigest(), checksum)

        self.write_readings(rows.replace("05:03:54,13", "05:03:54,23"))
        with patch("sys.argv", self.args):
            self.assertEqual(main(), 0)
        self.assertEqual(self.read_rows("forecasts.csv")[0], first)
        self.assertEqual(self.read_rows("replay.csv")[3]["residual_c"], "13.0")

    def test_missing_input_identifies_the_expected_file(self) -> None:
        with patch("sys.argv", self.args), self.assertRaises(FileNotFoundError) as error:
            main()
        self.assertEqual(Path(error.exception.filename), self.source)
        self.assertFalse(self.output.exists())

    def test_duplicate_and_off_grid_timestamps_are_rejected(self) -> None:
        for second in ("05:00:54", "05:01:53"):
            with self.subTest(second=second):
                self.write_readings(f"2022-01-01T05:00:54,10\n2022-01-01T{second},11\n")
                with patch("sys.argv", self.args), self.assertRaisesRegex(ValueError, "sampling grid"):
                    main()
                self.assertFalse(self.output.exists())

    def test_short_series_without_scored_pairs_reports_unavailable_metrics(self) -> None:
        self.write_readings("2022-01-01T05:00:00+02:00,10\n")
        with patch("sys.argv", self.args):
            self.assertEqual(main(), 0)
        manifest = json.loads((self.stage / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["possible_pairs"], 0)
        self.assertIsNone(manifest["mae_c"])
        self.assertIsNone(manifest["coverage"])
        self.assertEqual(self.read_rows("forecasts.csv")[0]["issued_at"], "2022-01-01T03:00:00+00:00")
