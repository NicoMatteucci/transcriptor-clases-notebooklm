"""Tests unitarios para limpieza de bucles ASR y generador de 00_INDICE.md."""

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
from src.asr_cleanup import clean_asr_repetitions
from src.extractor import ExtractionResult
from src.manifest import upsert_manifest_entry, write_notebooklm_index
from src.transcriber import TranscriptionResult, TranscriptSegment


class TestAsrCleanupAndIndex(unittest.TestCase):
    def test_clean_asr_repetitions_real_loops_and_no_false_positives(self) -> None:
        segments = [
            TranscriptSegment(0.0, 4.0, "M" * 120),
            TranscriptSegment(4.0, 12.0, ("No, " * 25).strip()),
            TranscriptSegment(12.0, 16.0, "Sí, sí, ahora calculamos 2*RE y V1 con 100000 ohms."),
            TranscriptSegment(16.0, 20.0, "Bueno, bueno, veamos el modelo de Giacoletto en 1000 mV."),
            TranscriptSegment(20.0, 24.0, "Arranca AAAAAAAAAAAAAAAAAAAA sigue la ecuación Vbe = 0.7 V."),
            # 7 segmentos consecutivos idénticos (bucle multi-segmento)
            TranscriptSegment(30.0, 31.0, "Claro."),
            TranscriptSegment(31.0, 32.0, "Claro."),
            TranscriptSegment(32.0, 33.0, "Claro."),
            TranscriptSegment(33.0, 34.0, "Claro."),
            TranscriptSegment(34.0, 35.0, "Claro."),
            TranscriptSegment(35.0, 36.0, "Claro."),
            TranscriptSegment(36.0, 37.0, "Claro."),
        ]
        cleaned, stats = clean_asr_repetitions(segments)

        # Segmento "M"*120 eliminado
        self.assertGreaterEqual(stats.char_runs_cleaned, 2)
        self.assertGreaterEqual(stats.phrase_loops_cleaned, 2)
        self.assertGreaterEqual(stats.segments_dropped, 6)  # 1 noise + 5 dup segments

        texts = [s.text for s in cleaned]
        # Sin falsos positivos en expresiones normales, ecuaciones ni números largos
        self.assertIn("Sí, sí, ahora calculamos 2*RE y V1 con 100000 ohms.", texts)
        self.assertIn("Bueno, bueno, veamos el modelo de Giacoletto en 1000 mV.", texts)
        # Bucle "No, "*25 colapsado con marcador
        self.assertTrue(any("[repetición ASR omitida]" in t and t.startswith("No, no") for t in texts))
        # Texto real alrededor de racha "AAA..." preservado
        self.assertTrue(any("Arranca sigue la ecuación Vbe = 0.7 V." == t for t in texts))
        # Bucle multi-segmento reducido a 2 ocurrencias
        self.assertEqual(sum(1 for t in texts if t.startswith("Claro.")), 2)

    def test_write_notebooklm_index_and_cli_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            out_dir = d / "Curso_Electronica"
            tr_dir = out_dir / "transcripts"
            tr_dir.mkdir(parents=True)

            # Una clase con manifiesto y otra preexistente sin manifiesto
            (tr_dir / "Clase 01 - Diferencial.txt").write_text("# Clase 01\n", encoding="utf-8")
            (tr_dir / "Clase 02 - Espejo.txt").write_text("# Clase 02\n", encoding="utf-8")
            upsert_manifest_entry(
                out_dir,
                "Clase 01 - Diferencial",
                {
                    "display_name": "Clase 01 - Diferencial",
                    "engine": "faster-whisper",
                    "model": "small",
                    "duration_seconds": 3600.0,
                    "rtf_total": 0.07,
                    "language": "es",
                    "created_at": "2026-12-18T16:00:00-03:00",
                },
            )

            idx_path = write_notebooklm_index(out_dir, course_title="Electrónica Aplicada I")
            self.assertEqual(idx_path, tr_dir / "00_INDICE.md")
            md = idx_path.read_text(encoding="utf-8")
            self.assertIn("# Índice de Transcripciones — Electrónica Aplicada I", md)
            self.assertIn("**Clases listas:** 2", md)
            self.assertIn("01:00:00", md)
            self.assertIn("`Clase 01 - Diferencial.txt`", md)
            self.assertIn("`Clase 02 - Espejo.txt`", md)
            self.assertIn("faster-whisper / small", md)
            self.assertIn("0.07x", md)

            # Verificar integración end-to-end en main.py (limpieza ASR + 00_INDICE.md + log)
            zp = d / "lote.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("Clase 18 - Giacoletto.mp4", b"mp4")

            out_cli = d / "out_cli"
            fake_extract = ExtractionResult(
                audio_path=out_cli / "audio" / "Clase 18 - Giacoletto.opus",
                method="pipe",
                elapsed_seconds=1.0,
                moov_atom_fallback=False,
            )
            fake_tr = MagicMock()
            fake_tr.transcribe.return_value = TranscriptionResult(
                segments=[
                    TranscriptSegment(0.0, 5.0, "M" * 40),
                    TranscriptSegment(5.0, 12.0, ("No, " * 12).strip()),
                    TranscriptSegment(12.0, 18.0, "Calculamos 2*RE con 100000 ohms."),
                ],
                language="es",
                language_probability=0.99,
                duration=60.0,
                elapsed_seconds=3.0,
            )

            def _fake_extract_zip(zip_path, entry, output_opus, **kwargs):
                output_opus.parent.mkdir(parents=True, exist_ok=True)
                output_opus.write_bytes(b"OggS")
                return fake_extract

            out_buf = io.StringIO()
            with (
                patch("main.check_ffmpeg_available", return_value="ffmpeg"),
                patch("main.extract_audio_from_zip", side_effect=_fake_extract_zip),
                patch("main.WhisperTranscriber", return_value=fake_tr),
                redirect_stdout(out_buf),
            ):
                rc = main([str(zp), "-o", str(out_cli), "--watchdog-seconds", "0"])

            self.assertEqual(rc, 0)
            txt_body = (out_cli / "transcripts" / "Clase 18 - Giacoletto.txt").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("MMMMMMMMMM", txt_body)
            self.assertIn("[repetición ASR omitida]", txt_body)
            self.assertIn("Calculamos 2*RE con 100000 ohms.", txt_body)
            self.assertTrue((out_cli / "transcripts" / "00_INDICE.md").is_file())
            self.assertIn("[ASR-CLEAN]", out_buf.getvalue())
            self.assertIn("[INDICE]", out_buf.getvalue())

            # Verificar flags en build_cli_command
            cmd_off = gui.build_cli_command(
                gui.RunConfig(
                    input_path=zp,
                    output_dir=out_cli,
                    clean_asr_loops=False,
                    write_index=False,
                ),
                Path("main.py"),
                "python.exe",
            )
            self.assertIn("--no-clean-asr-loops", cmd_off)
            self.assertIn("--no-write-index", cmd_off)


if __name__ == "__main__":
    unittest.main()
