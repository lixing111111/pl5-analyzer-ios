import concurrent.futures
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT_DIR / "ios_app" / "Resources" / "web"

for p in (str(ROOT_DIR), str(WEB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestIOSEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="pl5_ios_engine_test_"))
        for fname in (
            "pl5_history.json",
            "pl5_history.csv",
            "pl5_history_full.json",
            "pl5_history_full.csv",
        ):
            shutil.copy2(ROOT_DIR / fname, self.tmpdir / fname)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_get_data_and_health_return_valid_dashboard_summary(self) -> None:
        import ios_engine

        init_info = ios_engine.init_engine(str(self.tmpdir))
        self.assertEqual(init_info["status"], "ok")

        health = ios_engine.handle_request("GET", "/api/health", "{}")
        self.assertEqual(health["status"], 200)
        self.assertEqual(health["payload"]["status"], "ok")
        self.assertTrue(health["payload"]["ios"])

        data_resp = ios_engine.handle_request("GET", "/api/data", "{}")
        self.assertEqual(data_resp["status"], 200)
        self.assertIn("latest", data_resp["payload"])
        self.assertIn("omissions", data_resp["payload"])
        self.assertIn("windows", data_resp["payload"])
        self.assertEqual(data_resp["persist_files"], {})

    def test_refresh_with_valid_xml_merges_full_history_and_returns_4_persist_files(self) -> None:
        import ios_engine

        ios_engine.init_engine(str(self.tmpdir))
        before_full = json.loads((self.tmpdir / "pl5_history_full.json").read_text(encoding="utf-8"))
        before_full_issues = {item["issue"] for item in before_full}
        self.assertNotIn("26350", before_full_issues)

        mock_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            "<xml>"
            '<row expect="26350" opencode="7,3,9,1,4" opentime="2026-12-26 21:25:00"/>'
            '<row expect="26349" opencode="2,8,0,5,6" opentime="2026-12-25 21:25:00"/>'
            "</xml>"
        ).encode("utf-8")

        resp = ios_engine.handle_request(
            "POST",
            "/api/refresh",
            "{}",
            upstream_xml_bytes=mock_xml,
        )
        self.assertEqual(resp["status"], 200)
        self.assertFalse(resp["payload"]["fallback"])
        self.assertEqual(resp["payload"]["data_source"], "online")
        self.assertEqual(resp["payload"]["latest"]["issue"], "26350")

        persist = resp["persist_files"]
        self.assertEqual(
            set(persist.keys()),
            {
                "pl5_history.json",
                "pl5_history.csv",
                "pl5_history_full.json",
                "pl5_history_full.csv",
            },
        )

        hist_90 = json.loads(persist["pl5_history.json"])
        self.assertLessEqual(len(hist_90), 90)
        self.assertEqual(hist_90[0]["issue"], "26350")

        hist_full = json.loads(persist["pl5_history_full.json"])
        full_issues = [item["issue"] for item in hist_full]
        self.assertEqual(len(full_issues), len(set(full_issues)), "Full history must not contain duplicates")
        self.assertEqual(full_issues[0], "26350")
        self.assertIn("26349", full_issues)
        self.assertIn("26342", full_issues)  # preserved from prior pl5_history.json
        self.assertGreater(len(hist_full), len(before_full))

    def test_refresh_offline_or_corrupted_xml_falls_back_without_corrupting_files(self) -> None:
        import ios_engine

        ios_engine.init_engine(str(self.tmpdir))
        orig_hist = (self.tmpdir / "pl5_history.json").read_bytes()
        orig_full = (self.tmpdir / "pl5_history_full.json").read_bytes()

        # Case 1: completely offline
        offline = ios_engine.handle_request(
            "POST",
            "/api/refresh",
            "{}",
            upstream_xml_bytes=None,
            upstream_error="网络连接已断开",
        )
        self.assertEqual(offline["status"], 200)
        self.assertTrue(offline["payload"]["fallback"])
        self.assertIn("网络连接已断开", offline["payload"]["warning"])
        self.assertEqual(offline["persist_files"], {})

        # Case 2: corrupted/non-XML response
        corrupted = ios_engine.handle_request(
            "POST",
            "/api/refresh",
            "{}",
            upstream_xml_bytes=b"<html>502 Bad Gateway</html>",
        )
        self.assertEqual(corrupted["status"], 200)
        self.assertTrue(corrupted["payload"]["fallback"])
        self.assertEqual(corrupted["persist_files"], {})

        self.assertEqual((self.tmpdir / "pl5_history.json").read_bytes(), orig_hist)
        self.assertEqual((self.tmpdir / "pl5_history_full.json").read_bytes(), orig_full)

    def test_ml_patterns_and_fusion_run_synchronously_without_threads(self) -> None:
        import ios_engine

        ios_engine.init_engine(str(self.tmpdir))

        def _forbid_threads(*_args, **_kwargs):
            raise RuntimeError("Threads are disabled in Pyodide WASM")

        with mock.patch.object(concurrent.futures, "ThreadPoolExecutor", side_effect=_forbid_threads):
            rp = ios_engine.handle_request(
                "POST",
                "/api/recent_patterns",
                json.dumps({"window": 20, "horizon": 3, "backtest_draws": 60, "include_oos_backtest": True}),
            )
            self.assertEqual(rp["status"], 200, rp)
            self.assertIn("active_rules", rp["payload"])
            self.assertIn("recent_backtest_summary", rp["payload"])

            cf = ios_engine.handle_request(
                "POST",
                "/api/combined_fusion",
                json.dumps({"window": 20, "horizon": 3, "gamma": 1.0, "backtest_draws": 60}),
            )
            self.assertEqual(cf["status"], 200, cf)
            self.assertIn("pillar_matrix", cf["payload"])
            self.assertIn("hedge_weights", cf["payload"])

            ml_local = ios_engine.handle_request(
                "POST",
                "/api/ml_predict",
                json.dumps({"full_history": False, "train_window": 90, "include_backtest": False}),
            )
            self.assertEqual(ml_local["status"], 200, ml_local)
            self.assertIn("predicted_front4", ml_local["payload"])
            self.assertIn("positions", ml_local["payload"])

            ml_full = ios_engine.handle_request(
                "POST",
                "/api/ml_predict",
                json.dumps({"full_history": True, "include_backtest": True, "backtest_draws": 20}),
            )
            self.assertEqual(ml_full["status"], 200, ml_full)
            self.assertIn("predicted_front4", ml_full["payload"])
            self.assertIn("backtest", ml_full["payload"])


if __name__ == "__main__":
    unittest.main()
