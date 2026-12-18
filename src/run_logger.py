"""Logger persistente por corrida, heartbeat periódico, watchdog faulthandler y helper read1."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import faulthandler
import io
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any

DEFAULT_WATCHDOG_SECONDS = 90
DEFAULT_HEARTBEAT_INTERVAL = 15.0
DEFAULT_DUMP_POLL_INTERVAL = 0.5
DEFAULT_STALL_CONSOLE_SECONDS = 60.0


def format_log_timestamp() -> str:
    """Devuelve timestamp local con milisegundos: YYYY-MM-DD HH:MM:SS.mmm."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def create_default_log_path(output_dir: Path, include_pid: bool = True) -> Path:
    """Genera la ruta estándar <output_dir>/logs/run_YYYYMMDD_HHMMSS[_<pid>].log."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"run_{stamp}_{os.getpid()}.log" if include_pid else f"run_{stamp}.log"
    return output_dir / "logs" / name


def append_log_line(log_path: Path, message: str, prefix: str = "GUI") -> None:
    """Agrega una o más líneas con timestamp UTF-8 a un archivo de log de forma segura."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ts = format_log_timestamp()
        lines = message.splitlines() or [""]
        with open(log_path, "a", encoding="utf-8", errors="replace") as fh:
            for line in lines:
                fh.write(f"[{ts}] [{prefix}] {line}\n")
            fh.flush()
    except OSError:
        pass


def read_stream_chunk(stream: Any, size: int = 4096) -> bytes:
    """Lee un chunk sin bloquear hasta llenar `size` bytes (usa read1 o os.read).

    Evita el buffering de 4096 bytes de `BufferedReader.read(4096)` en pipes de subprocesos,
    entregando cada línea tan pronto como llega del proceso hijo.
    """
    read1 = getattr(stream, "read1", None)
    if callable(read1):
        return read1(size)
    fileno = getattr(stream, "fileno", None)
    if callable(fileno):
        try:
            fd = fileno()
            if isinstance(fd, int) and fd >= 0:
                return os.read(fd, size)
        except (OSError, ValueError, io.UnsupportedOperation):
            pass
    return stream.read(size)


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


@dataclass
class RunState:
    """Estado compartido de etapa y progreso para el heartbeat y diagnóstico."""

    stage: str = "init"
    video: str = ""
    stage_started_at: float = 0.0
    last_progress_at: float = 0.0


class RunLogger:
    """Logger persistente con flush inmediato, heartbeat y watchdog faulthandler."""

    def __init__(
        self,
        log_path: Path,
        watchdog_seconds: int = DEFAULT_WATCHDOG_SECONDS,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        dump_poll_interval: float = DEFAULT_DUMP_POLL_INTERVAL,
        stall_console_seconds: float = DEFAULT_STALL_CONSOLE_SECONDS,
        console_warn_cb: Callable[[str], None] | None = None,
    ) -> None:
        if watchdog_seconds < 0:
            raise ValueError("watchdog_seconds debe ser mayor o igual a 0.")
        self.log_path = log_path
        self.watchdog_seconds = watchdog_seconds
        self.heartbeat_interval = max(0.2, float(heartbeat_interval))
        self.dump_poll_interval = max(0.05, float(dump_poll_interval))
        self.stall_console_seconds = max(1.0, float(stall_console_seconds))
        self._console_warn_cb = console_warn_cb

        now = time.monotonic()
        self.state = RunState(
            stage="init",
            video="",
            stage_started_at=now,
            last_progress_at=now,
        )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._fh: io.TextIOWrapper | None = None
        self._last_watchdog_arm = 0.0

    @property
    def dump_req_path(self) -> Path:
        return self.log_path.with_name(f"{self.log_path.name}.dump_req")

    @property
    def dump_done_path(self) -> Path:
        return self.log_path.with_name(f"{self.log_path.name}.dump_done")

    def __enter__(self) -> RunLogger:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc is not None:
            self.log_exception("Excepción no controlada", exc)
        self.close()

    def start(self) -> None:
        """Abre el archivo de log, arma faulthandler y arranca el hilo de heartbeat/watchdog."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_unlink(self.dump_req_path)
        _safe_unlink(self.dump_done_path)

        with self._lock:
            self._fh = open(self.log_path, "a", encoding="utf-8", errors="replace")
            self._arm_watchdog_locked()

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="RunLoggerWatchdog",
            daemon=True,
        )
        self._thread.start()

    def _arm_watchdog_locked(self) -> None:
        if self.watchdog_seconds <= 0 or self._fh is None or self._fh.closed:
            return
        try:
            faulthandler.cancel_dump_traceback_later()
            faulthandler.dump_traceback_later(
                self.watchdog_seconds,
                repeat=True,
                file=self._fh,
            )
            self._last_watchdog_arm = time.monotonic()
        except (OSError, ValueError, RuntimeError):
            pass

    def _cancel_watchdog_locked(self) -> None:
        try:
            faulthandler.cancel_dump_traceback_later()
        except Exception:
            pass

    def _write_locked(self, message: str, prefix: str = "MAIN") -> None:
        if self._fh is None or self._fh.closed:
            return
        ts = format_log_timestamp()
        lines = message.splitlines() or [""]
        for line in lines:
            self._fh.write(f"[{ts}] [{prefix}] {line}\n")
        self._fh.flush()

    def log(self, message: str, prefix: str = "MAIN") -> None:
        """Escribe un mensaje con timestamp y flush inmediato al archivo .log."""
        with self._lock:
            self._write_locked(message, prefix=prefix)

    def log_exception(self, context: str, exc: BaseException | None = None) -> None:
        """Escribe el traceback completo en el archivo .log."""
        tb_text = traceback.format_exc()
        if tb_text.strip() == "NoneType: None" and exc is not None:
            tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        detail = f"{context}: {exc}\n{tb_text}".strip()
        self.log(detail, prefix="ERROR")

    def set_stage(self, stage: str, video: str | None = None) -> None:
        """Actualiza la etapa actual, reinicia temporizadores y rearma faulthandler."""
        now = time.monotonic()
        with self._lock:
            self.state.stage = stage
            if video is not None:
                self.state.video = video
            self.state.stage_started_at = now
            self.state.last_progress_at = now
            video_label = self.state.video or "-"
            self._write_locked(f"stage={stage} | video={video_label}", prefix="STAGE")
            self._arm_watchdog_locked()

    def touch_progress(self) -> None:
        """Registra actividad reciente de progreso y rearma el watchdog con throttling."""
        now = time.monotonic()
        with self._lock:
            self.state.last_progress_at = now
            if self.watchdog_seconds > 0 and (now - self._last_watchdog_arm) >= 5.0:
                self._arm_watchdog_locked()

    def dump_backtrace_now(
        self,
        header: str = "=== DUMP DE BACKTRACE SOLICITADO AL DETENER ===",
    ) -> None:
        """Vuelca el stack de todos los hilos al archivo .log inmediatamente."""
        with self._lock:
            if self._fh is None or self._fh.closed:
                return
            now = time.monotonic()
            stage_elapsed = now - self.state.stage_started_at
            since_progress = now - self.state.last_progress_at
            self._write_locked(header, prefix="WATCHDOG")
            self._write_locked(
                f"Estado al volcar: stage={self.state.stage} | "
                f"video={self.state.video or '-'} | "
                f"etapa={stage_elapsed:.1f}s | sin_progreso={since_progress:.1f}s",
                prefix="WATCHDOG",
            )
            try:
                self._fh.flush()
                faulthandler.dump_traceback(file=self._fh, all_threads=True)
                self._fh.flush()
            except (OSError, ValueError, RuntimeError) as exc:
                self._write_locked(f"No se pudo volcar backtrace: {exc}", prefix="WATCHDOG")
            self._write_locked("=== FIN DUMP DE BACKTRACE ===", prefix="WATCHDOG")

    def _handle_dump_request_if_present(self) -> None:
        if not self.dump_req_path.exists():
            return
        self.dump_backtrace_now("=== DUMP DE BACKTRACE SOLICITADO AL DETENER ===")
        _safe_unlink(self.dump_req_path)
        try:
            self.dump_done_path.write_text("ok\n", encoding="utf-8")
        except OSError:
            pass

    def _emit_heartbeat(self) -> None:
        now = time.monotonic()
        with self._lock:
            stage = self.state.stage
            video = self.state.video or "-"
            stage_elapsed = now - self.state.stage_started_at
            since_progress = now - self.state.last_progress_at
            self._write_locked(
                f"stage={stage} | video={video} | "
                f"etapa={stage_elapsed:.1f}s | sin_progreso={since_progress:.1f}s",
                prefix="HEARTBEAT",
            )

        if since_progress >= self.stall_console_seconds and self._console_warn_cb is not None:
            try:
                self._console_warn_cb(
                    f"    [HEARTBEAT] Etapa '{stage}' activa hace {stage_elapsed:.0f}s "
                    f"(sin nuevo progreso hace {since_progress:.0f}s; log: {self.log_path.name})"
                )
            except Exception:
                pass

    def _monitor_loop(self) -> None:
        last_hb = time.monotonic()
        while not self._stop_event.wait(self.dump_poll_interval):
            self._handle_dump_request_if_present()
            now = time.monotonic()
            if (now - last_hb) >= self.heartbeat_interval:
                last_hb = now
                self._emit_heartbeat()

    def close(self) -> None:
        """Detiene el hilo watchdog, cancela faulthandler y cierra el archivo de log."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

        with self._lock:
            self._cancel_watchdog_locked()
            if self._fh is not None and not self._fh.closed:
                try:
                    self._fh.flush()
                    self._fh.close()
                except OSError:
                    pass
            self._fh = None

        _safe_unlink(self.dump_req_path)
        _safe_unlink(self.dump_done_path)
