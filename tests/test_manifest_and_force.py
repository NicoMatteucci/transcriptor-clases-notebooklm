"""Tests unitarios para .manifest.json, --force y abrir .txt desde el selector."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import gui
from main import main
from src.extractor import ExtractionResult
from src.manifest import (
    format_manifest_badge,
    get_manifest_path,
    load_manifest,
    save_manifest,
    upsert_manifest_entry,
)
from src.transcriber import TranscriptionResult, TranscriptSegment


class TestManifestAndForce(unittest.TestCase):
    def test_manifest_atomic_rw_and_badge_formatting(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            self.assertEqual(load_manifest(out_dir), {})

            # Corrupt manifest -> returns {} gracefully
            get_manifest_path(out_dir).write_text("{corrupto", encoding="utf-8")
            self.assertEqual(load_manifest(out_dir), {})

            upsert_manifest_entry(
                out_dir,
                "Clase 01",
                {"model": "small", "rtf_total": 0.0712, "engine": "faster-whisper"},
            )
            upsert_manifest_entry(
                out_dir,
                "Clase 02",
                {"model": "ggml-large-v3-turbo-q5_0", "rtf_total": 0.052, "engine": "whisper-cpp-vulkan"},
            )
            self.assertFalse(get_manifest_path(out_dir).with_name(".manifest.json.tmp").exists())
            loaded = load_manifest(out_dir)
            self.assertEqual(set(loaded.keys()), {"Clase 01", "Clase 02"})
            self.assertEqual(format_manifest_badge(loaded["Clase 01"]), "✓ small · 0.07x")
            self.assertEqual(format_manifest_badge(loaded["Clase 02"]), "✓ turbo-q5_0 · 0.05x")
            self.assertEqual(format_manifest_badge(None), "✓ lista")

            # Also verify save_manifest roundtrip
            save_manifest(out_dir, {"Solo": {"model": "medium"}})
            self.assertEqual(format_manifest_badge(load_manifest(out_dir)["Solo"]), "✓ medium")

    def test_cli_force_overrides_skip_and_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            zp = d / "clases.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("Clase 01 - Diff.mp4", b"video-bytes")

            out_dir = d / "out"
            txt_path = out_dir / "transcripts" / "Clase 01 - Diff.txt"
            txt_path.parent.mkdir(parents=True)
            txt_path.write_text("vieja transcripcion", encoding="utf-8")

            # Without --force -> skips and keeps old text
            buf_skip = io.StringIO()
            with (
                patch("main.check_ffmpeg_available", return_value="ffmpeg"),
                redirect_stdout(buf_skip),
            ):
                rc_skip = main([str(zp), "-o", str(out_dir), "--watchdog-seconds", "0"])
            self.assertEqual(rc_skip, 0)
            self.assertIn("[SKIP]", buf_skip.getvalue())
            self.assertEqual(txt_path.read_text(encoding="utf-8"), "vieja transcripcion")

            # With --force -> re-transcribes, overwrites .txt cleanly and writes .manifest.json
            fake_extract = ExtractionResult(
                audio_path=out_dir / "audio" / "Clase 01 - Diff.opus",
                method="pipe",
                elapsed_seconds=1.5,
                moov_atom_fallback=False,
            )
            fake_tr_result = TranscriptionResult(
                segments=[TranscriptSegment(0.0, 10.0, "Nueva clase MOSFET.")],
                language="es",
                language_probability=0.99,
                duration=100.0,
                elapsed_seconds=5.5,
            )
            fake_tr = MagicMock()
            fake_tr.transcribe.return_value = fake_tr_result

            def _fake_extract_zip(zip_path, entry, output_opus, **kwargs):
                output_opus.parent.mkdir(parents=True, exist_ok=True)
                output_opus.write_bytes(b"OggS-fake")
                return fake_extract

            buf_force = io.StringIO()
            with (
                patch("main.check_ffmpeg_available", return_value="ffmpeg"),
                patch("main.extract_audio_from_zip", side_effect=_fake_extract_zip),
                patch("main.WhisperTranscriber", return_value=fake_tr),
                redirect_stdout(buf_force),
            ):
                rc_force = main(
                    [
                        str(zp),
                        "-o",
                        str(out_dir),
                        "--model",
                        "small",
                        "--beam-size",
                        "2",
                        "--batch-size",
                        "8",
                        "--force",
                        "--watchdog-seconds",
                        "0",
                    ]
                )
            self.assertEqual(rc_force, 0)
            self.assertIn("[FORCE]", buf_force.getvalue())
            new_txt = txt_path.read_text(encoding="utf-8")
            self.assertIn("Nueva clase MOSFET.", new_txt)
            self.assertNotIn("manifest", new_txt.lower())

            manifest = load_manifest(out_dir)
            self.assertIn("Clase 01 - Diff", manifest)
            entry = manifest["Clase 01 - Diff"]
            self.assertEqual(entry["model"], "small")
            self.assertEqual(entry["beam_size"], 2)
            self.assertEqual(entry["batch_size"], 8)
            self.assertEqual(entry["segments"], 1)
            self.assertAlmostEqual(entry["rtf_total"], 0.07, places=2)

    def test_gui_manifest_badge_open_txt_and_force_flag(self) -> None:
        cmd_no_force = gui.build_cli_command(
            gui.RunConfig(input_path=Path("c.zip"), output_dir=Path("out"), force=False),
            Path("main.py"),
            "python.exe",
        )
        self.assertNotIn("--force", cmd_no_force)
        cmd_force = gui.build_cli_command(
            gui.RunConfig(input_path=Path("c.zip"), output_dir=Path("out"), force=True),
            Path("main.py"),
            "python.exe",
        )
        self.assertIn("--force", cmd_force)

        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            zp = d / "lote.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("Clase 01.mp4", b"v1")
                zf.writestr("Clase 02.mp4", b"v2")

            out_dir = d / "salida"
            (out_dir / "transcripts").mkdir(parents=True)
            txt1 = out_dir / "transcripts" / "Clase 01.txt"
            txt2 = out_dir / "transcripts" / "Clase 02.txt"
            txt1.write_text("ok 1", encoding="utf-8")
            txt2.write_text("ok 2", encoding="utf-8")
            upsert_manifest_entry(
                out_dir,
                "Clase 01",
                {"model": "small", "rtf_total": 0.07},
            )

            app = gui.TranscriberApp(config_path=d / "config.json")
            try:
                app.withdraw()
                app.output_dir_var.set(str(out_dir))
                app.input_path_var.set(str(zp))
                insp = gui.inspect_input_path(zp)
                app._apply_inspection_result(app._inspect_seq, insp)

                self.assertTrue(app._open_video_picker())
                self.assertEqual(app._video_row_badges["Clase 01.mp4"].cget("text"), "✓ small · 0.07x")
                self.assertEqual(app._video_row_badges["Clase 02.mp4"].cget("text"), "✓ lista")
                self.assertEqual(app._video_row_open_btns["Clase 01.mp4"].winfo_manager(), "grid")

                opened: list[Path] = []
                with patch("ui.app._open_folder_in_explorer", side_effect=opened.append):
                    app._open_transcript_file(insp.items[0])
                self.assertEqual(opened, [txt1])

                app.force_retranscribe_var.set(True)
                cfg = app._collect_run_config()
                self.assertTrue(cfg.force)
            finally:
                app._on_close_window()


if __name__ == "__main__":
    unittest.main()
