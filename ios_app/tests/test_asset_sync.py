import json
import os
import struct
import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
IOS_DIR = ROOT_DIR / "ios_app"


class TestAssetSyncAndAllowlist(unittest.TestCase):
    def test_gitignore_blocks_sensitive_and_generated_paths(self) -> None:
        gitignore = ROOT_DIR / ".gitignore"
        self.assertTrue(gitignore.is_file(), ".gitignore must exist at repo root")
        content = gitignore.read_text(encoding="utf-8")
        self.assertIn("*", content.splitlines())

        # Must be a git repo with sensitive paths ignored
        for ignored_path in [
            "android_app/keystore/pl5-release.jks",
            "android_app/keystore.properties",
            ".venv/bin/python",
            "_backup_20261215/pl5_web_app.py",
            "dist/PL5-Analyzer-arm64-v8a.apk",
            "ios_app/Resources/pyodide/pyodide.asm.wasm",
            "ios_app/Resources/pl5_python/pl5_web_app.py",
            "ios_app/Resources/pl5_data/pl5_history.json",
            "ios_app/Resources/web/index.html",
        ]:
            proc = subprocess.run(
                ["git", "-C", str(ROOT_DIR), "check-ignore", "-q", ignored_path],
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Expected {ignored_path} to be git-ignored",
            )

        # Core allowlisted paths must NOT be ignored
        for tracked_path in [
            ".gitignore",
            "pl5_web_app.py",
            "pl5_fetch_and_analyze.py",
            "pl5_ml_predictor.py",
            "pl5_recent_patterns.py",
            "pl5_combined_fusion.py",
            "pl5_history.json",
            "pl5_history_full.json",
            "ios_app/scripts/sync_pl5_assets.sh",
            ".github/workflows/build-ios-ipa.yml",
        ]:
            proc = subprocess.run(
                ["git", "-C", str(ROOT_DIR), "check-ignore", "-q", tracked_path],
                check=False,
            )
            self.assertNotEqual(
                proc.returncode,
                0,
                f"Expected {tracked_path} NOT to be git-ignored",
            )

    def test_sync_pl5_assets_copies_sources_seeds_and_injects_ios_hooks(self) -> None:
        script = IOS_DIR / "scripts" / "sync_pl5_assets.sh"
        self.assertTrue(script.is_file(), "sync_pl5_assets.sh must exist")
        proc = subprocess.run(["bash", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"sync failed: {proc.stderr}\n{proc.stdout}")

        py_dir = IOS_DIR / "Resources" / "pl5_python"
        for name in [
            "pl5_web_app.py",
            "pl5_fetch_and_analyze.py",
            "pl5_ml_predictor.py",
            "pl5_recent_patterns.py",
            "pl5_combined_fusion.py",
        ]:
            self.assertTrue((py_dir / name).is_file(), f"Missing synced python file {name}")

        data_dir = IOS_DIR / "Resources" / "pl5_data"
        for name in [
            "pl5_history.json",
            "pl5_history.csv",
            "pl5_history_full.json",
            "pl5_history_full.csv",
        ]:
            self.assertTrue((data_dir / name).is_file(), f"Missing synced seed data {name}")

        index_html = IOS_DIR / "Resources" / "web" / "index.html"
        self.assertTrue(index_html.is_file(), "Missing generated web/index.html")
        html = index_html.read_text(encoding="utf-8")
        self.assertIn('/ios/ios_styles.css', html)
        self.assertIn('<script src="/ios/ios_bridge.js"></script>', html)
        self.assertIn('class="ios-app"', html)
        bridge_pos = html.index('<script src="/ios/ios_bridge.js"></script>')
        inline_script_pos = html.index("<script>", bridge_pos)
        self.assertLess(bridge_pos, inline_script_pos)

    def test_generate_app_icon_creates_1024_png_and_xcassets(self) -> None:
        script = IOS_DIR / "scripts" / "generate_app_icon.py"
        self.assertTrue(script.is_file(), "generate_app_icon.py must exist")
        proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"icon gen failed: {proc.stderr}\n{proc.stdout}")

        icon_dir = IOS_DIR / "PL5Analyzer" / "Assets.xcassets" / "AppIcon.appiconset"
        png_path = icon_dir / "AppIcon-1024.png"
        self.assertTrue(png_path.is_file(), "Missing AppIcon-1024.png")
        raw = png_path.read_bytes()
        self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", raw[16:24])
        self.assertEqual((width, height), (1024, 1024))

        contents = json.loads((icon_dir / "Contents.json").read_text(encoding="utf-8"))
        self.assertEqual(contents["images"][0]["filename"], "AppIcon-1024.png")
        self.assertEqual(contents["images"][0]["size"], "1024x1024")


if __name__ == "__main__":
    unittest.main()
