"""Tests unitarios para tooltips, notificaciones al finalizar y drag-and-drop."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import gui
from ui.app import validate_dropped_path
from ui.notifications import notify_batch_complete
from ui.widgets import HoverTooltip


class TestUxPolish(unittest.TestCase):
    def test_tooltip_show_hide_and_destroy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = gui.TranscriberApp(config_path=Path(tmpdir) / "config.json")
            try:
                app.withdraw()
                self.assertGreaterEqual(len(app._tooltips), 14)
                tip = HoverTooltip(app.beam_entry, "Tooltip de prueba", delay_ms=50)
                self.assertTrue(tip.show())
                self.assertIsNotNone(tip._popup)
                assert tip._popup is not None
                self.assertTrue(tip._popup.winfo_exists())
                self.assertTrue(bool(tip._popup.overrideredirect()))
                tip.hide()
                self.assertIsNone(tip._popup)
                tip.destroy()
                self.assertFalse(tip.show())
            finally:
                app._on_close_window()

    def test_notifications_dispatch_and_suppression(self) -> None:
        # Unit test for notify_batch_complete helper
        with (
            patch("ui.notifications.play_completion_sound", return_value=True) as mock_snd,
            patch("ui.notifications.show_windows_toast", return_value=True) as mock_toast,
        ):
            self.assertFalse(
                notify_batch_complete("Listo", "OK: 1", enabled=False)
            )
            mock_snd.assert_not_called()
            mock_toast.assert_not_called()

            self.assertTrue(
                notify_batch_complete("Listo", "OK: 2 · Skip: 0 · Errores: 0", enabled=True)
            )
            mock_snd.assert_called_once_with(is_error=False)
            mock_toast.assert_called_once()

        # Integration inside TranscriberApp._handle_process_exit
        with tempfile.TemporaryDirectory() as tmpdir:
            app = gui.TranscriberApp(config_path=Path(tmpdir) / "config.json")
            try:
                app.withdraw()
                with patch("ui.app.notify_batch_complete") as mock_notify:
                    # setup_gpu must NOT notify
                    app._active_task_kind = "setup_gpu"
                    app._stop_requested = False
                    app._handle_process_exit(0)
                    mock_notify.assert_not_called()

                    # Manual stop must NOT notify
                    app._active_task_kind = "transcribe"
                    app._stop_requested = True
                    app._handle_process_exit(1)
                    mock_notify.assert_not_called()

                    # Transcribe completion DOES notify with summary
                    app._active_task_kind = "transcribe"
                    app._stop_requested = False
                    app._last_batch_succeeded = 2
                    app._last_batch_skipped = 1
                    app._last_batch_failed = 0
                    app._batch_total = 3
                    app._handle_process_exit(0)
                    mock_notify.assert_called_once()
                    args, kwargs = mock_notify.call_args
                    self.assertIn("OK: 2 · Skip: 1 · Errores: 0", args[1])
                    self.assertFalse(kwargs["is_error"])
                    self.assertTrue(kwargs["enabled"])
            finally:
                app._on_close_window()

    def test_drag_and_drop_validation_and_handler(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            zp = d / "clases.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("Clase 01.mp4", b"v1")
            mp4 = d / "Clase_Suelta.mp4"
            mp4.write_bytes(b"mp4")
            pdf = d / "apunte.pdf"
            pdf.write_bytes(b"%PDF")
            folder = d / "subcarpeta"
            folder.mkdir()

            self.assertEqual(validate_dropped_path(zp), (zp, None))
            self.assertEqual(validate_dropped_path(mp4), (mp4, None))
            self.assertEqual(validate_dropped_path(folder), (folder, None))
            p_bad, err_bad = validate_dropped_path(pdf)
            self.assertIsNone(p_bad)
            self.assertIn("Formato no soportado", err_bad or "")

            app = gui.TranscriberApp(config_path=d / "config.json")
            try:
                app.withdraw()
                if sys.platform == "win32":
                    self.assertIsNotNone(app._drop_target)
                    assert app._drop_target is not None
                    self.assertTrue(app._drop_target.attached)

                # Drop valid zip
                with patch.object(app, "_trigger_inspection") as mock_insp:
                    self.assertTrue(app.handle_dropped_paths([zp]))
                    self.assertEqual(app.input_path_var.get(), str(zp))
                    mock_insp.assert_called_once()

                # Drop unsupported pdf -> rejected without replacing input_path
                with patch.object(app, "_trigger_inspection") as mock_insp:
                    self.assertFalse(app.handle_dropped_paths([pdf]))
                    self.assertEqual(app.input_path_var.get(), str(zp))
                    mock_insp.assert_not_called()

                # Drop while running -> ignored
                app._is_running = True
                self.assertFalse(app.handle_dropped_paths([mp4]))
                self.assertEqual(app.input_path_var.get(), str(zp))
                app._is_running = False
            finally:
                app._on_close_window()


if __name__ == "__main__":
    unittest.main()
