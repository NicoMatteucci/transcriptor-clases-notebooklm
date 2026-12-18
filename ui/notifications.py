"""Notificaciones nativas de Windows y avisos sonoros al finalizar un lote."""

from __future__ import annotations

import subprocess
import sys
import threading
from xml.sax.saxutils import escape as xml_escape

DEFAULT_TOAST_APP_ID = "NicoMatteucci.TranscriptorClases.NotebookLM"


def play_completion_sound(is_error: bool = False) -> bool:
    """Reproduce un aviso sonoro sutil del sistema en Windows (sin bloquear ni crashear)."""
    if sys.platform != "win32":
        return False
    try:
        import winsound

        beep_type = winsound.MB_ICONHAND if is_error else winsound.MB_ICONASTERISK
        winsound.MessageBeep(beep_type)
        return True
    except Exception:
        return False


def _build_toast_powershell_script(title: str, message: str, app_id: str) -> str:
    safe_title = xml_escape(title).replace("'", "''")
    safe_msg = xml_escape(message).replace("'", "''")
    safe_app = app_id.replace("'", "''")
    return (
        "$ErrorActionPreference = 'SilentlyContinue'; "
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null; "
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null; "
        f"$xmlText = '<toast><visual><binding template=\"ToastGeneric\"><text>{safe_title}</text><text>{safe_msg}</text></binding></visual></toast>'; "
        "$doc = New-Object Windows.Data.Xml.Dom.XmlDocument; "
        "$doc.LoadXml($xmlText); "
        "$toast = New-Object Windows.UI.Notifications.ToastNotification $doc; "
        f"[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{safe_app}').Show($toast)"
    )


def show_windows_toast(
    title: str,
    message: str,
    *,
    app_id: str = DEFAULT_TOAST_APP_ID,
    background: bool = True,
) -> bool:
    """Dispara una notificación toast nativa de Windows en segundo plano (falla en silencio si no aplica)."""
    if sys.platform != "win32":
        return False

    script = _build_toast_powershell_script(title, message, app_id)
    cmd = [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        script,
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def _run() -> None:
        try:
            subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                timeout=8,
                check=False,
            )
        except Exception:
            pass

    if background:
        threading.Thread(target=_run, daemon=True).start()
    else:
        _run()
    return True


def notify_batch_complete(
    title: str,
    message: str,
    *,
    is_error: bool = False,
    enabled: bool = True,
    app_id: str = DEFAULT_TOAST_APP_ID,
) -> bool:
    """Emite sonido sutil + toast nativo de Windows al terminar una transcripción."""
    if not enabled:
        return False
    sound_ok = play_completion_sound(is_error=is_error)
    toast_ok = show_windows_toast(title, message, app_id=app_id, background=True)
    return bool(sound_ok or toast_ok)
