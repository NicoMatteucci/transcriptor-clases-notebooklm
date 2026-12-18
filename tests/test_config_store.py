"""Tests unitarios para persistencia de configuración en config.json."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import gui
from ui.config_store import (
    is_valid_geometry_string,
    load_gui_config,
    save_gui_config,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestConfigStore(unittest.TestCase):
    def test_geometry_validation_and_gitignore(self) -> None:
        self.assertTrue(is_valid_geometry_string("1120x820"))
        self.assertTrue(is_valid_geometry_string("1120x820+120+60"))
        self.assertFalse(is_valid_geometry_string("1x1+0+0"))
        self.assertFalse(is_valid_geometry_string("invalido"))

        gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("config.json", gi.splitlines())
        proc = subprocess.run(
            ["git", "check-ignore", "config.json"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)

    def test_atomic_save_load_corrupt_and_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            cfg_file = d / "config.json"

            # Missing file -> empty dict, no warnings
            data_empty, warns_empty = load_gui_config(cfg_file)
            self.assertEqual(data_empty, {})
            self.assertEqual(warns_empty, [])

            # Corrupt JSON -> empty dict + warning, no crash
            cfg_file.write_text("{corrupto json!!!", encoding="utf-8")
            data_bad, warns_bad = load_gui_config(cfg_file)
            self.assertEqual(data_bad, {})
            self.assertEqual(len(warns_bad), 1)

            # Nonexistent input_path -> cleared with warning
            existing_zip = d / "clase_ok.zip"
            existing_zip.write_bytes(b"PK")
            save_gui_config(
                cfg_file,
                {
                    "input_path": str(d / "ruta_borrada.zip"),
                    "output_dir": str(d / "mi_salida"),
                    "mode": gui.MODE_AMD_VULKAN,
                    "model": "small-q5_1",
                    "beam_size": "2",
                    "best_of": "1",
                    "auto_collapse": False,
                    "clean_asr_loops": True,
                    "generate_index": False,
                    "geometry": "1200x850+50+40",
                    "zoomed": True,
                },
            )
            self.assertFalse(cfg_file.with_name("config.json.tmp").exists())
            loaded, warns = load_gui_config(cfg_file)
            self.assertEqual(loaded["input_path"], "")
            self.assertEqual(loaded["output_dir"], str(d / "mi_salida"))
            self.assertEqual(loaded["mode"], gui.MODE_AMD_VULKAN)
            self.assertEqual(loaded["auto_collapse"], False)
            self.assertEqual(loaded["generate_index"], False)
            self.assertEqual(loaded["geometry"], "1200x850+50+40")
            self.assertTrue(loaded["zoomed"])
            self.assertEqual(len(warns), 1)

    def test_gui_roundtrip_and_restore_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            cfg_file = d / "config.json"

            app1 = gui.TranscriberApp(config_path=cfg_file)
            try:
                app1.withdraw()
                app1._on_mode_changed(gui.MODE_AMD_VULKAN)
                app1.model_var.set("medium-q5_0")
                app1.beam_size_var.set("3")
                app1.vk_best_of_var.set("2")
                app1.output_dir_var.set(str(d / "salida_custom"))
                app1.srt_var.set(True)
                app1.auto_collapse_var.set(False)
                app1.clean_asr_loops_var.set(False)
                app1.generate_index_var.set(False)
                app1._on_close_window()
            except Exception:
                app1._on_close_window()
                raise

            self.assertTrue(cfg_file.is_file())
            raw_saved = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertEqual(raw_saved["model"], "medium-q5_0")
            self.assertEqual(raw_saved["beam_size"], "3")
            self.assertEqual(raw_saved["srt"], True)

            app2 = gui.TranscriberApp(config_path=cfg_file)
            try:
                app2.withdraw()
                self.assertEqual(app2.mode_var.get(), gui.MODE_AMD_VULKAN)
                self.assertEqual(app2.model_var.get(), "medium-q5_0")
                self.assertEqual(app2.beam_size_var.get(), "3")
                self.assertEqual(app2.vk_best_of_var.get(), "2")
                self.assertEqual(app2.output_dir_var.get(), str(d / "salida_custom"))
                self.assertTrue(app2.srt_var.get())
                self.assertFalse(app2.auto_collapse_var.get())
                self.assertFalse(app2.clean_asr_loops_var.get())
                self.assertFalse(app2.generate_index_var.get())

                # Restore defaults resets values and updates config.json
                app2._restore_defaults()
                self.assertEqual(app2.mode_var.get(), gui.MODE_CPU)
                self.assertEqual(app2.model_var.get(), "small")
                self.assertEqual(app2.output_dir_var.get(), "salida_clases")
                self.assertTrue(app2.auto_collapse_var.get())
                restored_disk = json.loads(cfg_file.read_text(encoding="utf-8"))
                self.assertEqual(restored_disk["mode"], gui.MODE_CPU)
                self.assertEqual(restored_disk["output_dir"], "salida_clases")
            finally:
                app2._on_close_window()


if __name__ == "__main__":
    unittest.main()
