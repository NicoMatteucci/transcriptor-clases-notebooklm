"""Extracción de audio optimizado para voz (Opus o WAV 16 kHz) desde ZIP o videos sueltos."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import IO, Literal
import zipfile

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
)

AudioTargetFormat = Literal["opus", "wav"]
DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WHITESPACE_RE = re.compile(r"\s+")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_MOOV_ATOM_MARKERS: tuple[str, ...] = (
    "moov atom not found",
    "moov atom",
    "stream 0, offset",
    "invalid data found when processing input",
)


class FFmpegNotFoundError(RuntimeError):
    """Error lanzado cuando ffmpeg no está disponible en el PATH."""


class AudioExtractionError(RuntimeError):
    """Error lanzado cuando no se pudo extraer el audio de un video."""


@dataclass(frozen=True)
class VideoEntry:
    """Representa un video encontrado dentro de un archivo ZIP o en disco."""

    zip_member: str
    display_name: str
    safe_name: str
    extension: str
    file_size: int

    @property
    def basename(self) -> str:
        """Nombre de archivo literal, ignorando carpetas internas (soporta '/' y '\\')."""
        return PurePosixPath(self.zip_member.replace("\\", "/")).name


@dataclass(frozen=True)
class ExtractionResult:
    """Resultado de la extracción de audio a formato Opus o WAV."""

    audio_path: Path
    method: Literal["pipe", "fallback", "direct"]
    elapsed_seconds: float
    pipe_error: str | None = None
    moov_atom_fallback: bool = False


def _safe_unlink(path: Path | None) -> None:
    """Elimina un archivo ignorando errores transitorios de handles abiertos en Windows."""
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def check_ffmpeg_available(ffmpeg_bin: str = "ffmpeg") -> str:
    """Valida que ffmpeg exista en el PATH y devuelve su ruta absoluta."""
    resolved = shutil.which(ffmpeg_bin)
    if resolved is None:
        raise FFmpegNotFoundError(
            "No se encontró 'ffmpeg' en el PATH del sistema. "
            "Instalalo en Windows con: winget install Gyan.FFmpeg "
            "y reiniciá la terminal."
        )
    return resolved


def is_supported_video_path(path: Path) -> bool:
    """Indica si una ruta corresponde a una extensión de video soportada."""
    return path.suffix.lower() in VIDEO_EXTENSIONS


def is_moov_atom_error(stderr_text: str) -> bool:
    """Indica si la salida de error de ffmpeg sugiere un MP4/MOV con moov atom al final."""
    lowered = stderr_text.lower()
    if "moov" in lowered:
        return True
    return any(marker in lowered for marker in _MOOV_ATOM_MARKERS)


def sanitize_filename(name: str, max_length: int = 120) -> str:
    """Convierte un nombre en un identificador seguro para archivos en Windows."""
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", name)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" .")

    if not cleaned:
        cleaned = "clase_sin_nombre"

    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"

    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(" .")

    return cleaned or "clase_sin_nombre"


def build_video_entry_from_file(video_path: Path) -> VideoEntry:
    """Construye un VideoEntry a partir de un archivo de video suelto en disco."""
    if not video_path.is_file():
        raise FileNotFoundError(f"No existe el archivo de video: {video_path}")
    if not is_supported_video_path(video_path):
        raise ValueError(f"Extensión de video no soportada: {video_path.suffix}")

    display_name = _WHITESPACE_RE.sub(" ", video_path.stem).strip() or "Clase sin nombre"
    safe_name = sanitize_filename(display_name)
    return VideoEntry(
        zip_member=video_path.name,
        display_name=display_name,
        safe_name=safe_name,
        extension=video_path.suffix.lower(),
        file_size=video_path.stat().st_size,
    )


def _is_ignored_zip_member(member_path: PurePosixPath) -> bool:
    """Ignora carpetas de metadatos de macOS y archivos ocultos auxiliares."""
    parts = member_path.parts
    if any(part == "__MACOSX" for part in parts):
        return True
    if member_path.name.startswith("._"):
        return True
    return False


def list_zip_videos(zip_path: Path) -> list[VideoEntry]:
    """Recorre un .zip y devuelve los videos soportados ordenados alfabéticamente."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"No existe el archivo ZIP: {zip_path}")

    raw_entries: list[tuple[zipfile.ZipInfo, PurePosixPath, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            normalized_name = info.filename.replace("\\", "/")
            if info.is_dir() or normalized_name.endswith("/"):
                continue
            member_path = PurePosixPath(normalized_name)
            if _is_ignored_zip_member(member_path):
                continue
            ext = member_path.suffix.lower()
            if ext in VIDEO_EXTENSIONS:
                raw_entries.append((info, member_path, normalized_name))

    raw_entries.sort(key=lambda item: item[2].casefold())

    used_names: dict[str, int] = {}
    videos: list[VideoEntry] = []

    for info, member_path, _ in raw_entries:
        display_name = _WHITESPACE_RE.sub(" ", member_path.stem).strip() or "Clase sin nombre"
        base_safe = sanitize_filename(display_name)
        key = base_safe.casefold()

        count = used_names.get(key, 0) + 1
        used_names[key] = count
        safe_name = base_safe if count == 1 else f"{base_safe}_{count}"

        videos.append(
            VideoEntry(
                zip_member=info.filename,
                display_name=display_name,
                safe_name=safe_name,
                extension=member_path.suffix.lower(),
                file_size=info.file_size,
            )
        )

    return videos


def _build_ffmpeg_command(
    ffmpeg_bin: str,
    input_source: str,
    output_path: Path,
    output_format: str | None = None,
    audio_format: AudioTargetFormat = "opus",
) -> list[str]:
    """Construye el comando ffmpeg optimizado para voz (Opus 32 kbps o WAV PCM 16 kHz mono).

    Fuerza `-f ogg` / `-f wav` cuando se escribe en rutas temporales `.part` (o cuando
    se solicita explícitamente) para evitar fallos de detección de contenedor por extensión.
    """
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        input_source,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    if audio_format == "wav":
        cmd.extend(["-c:a", "pcm_s16le"])
        default_container = "wav"
        expected_ext = ".wav"
    else:
        cmd.extend(["-c:a", "libopus", "-b:a", "32k"])
        default_container = "ogg"
        expected_ext = ".opus"

    resolved_format = output_format
    if resolved_format is None and output_path.suffix.lower() != expected_ext:
        resolved_format = default_container
    if resolved_format is not None:
        cmd.extend(["-f", resolved_format])
    cmd.append(str(output_path))
    return cmd


def _drain_stream(stream: IO[bytes] | None, collector: list[bytes]) -> None:
    """Lee un stream por completo en un hilo auxiliar para evitar deadlocks en pipes."""
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            collector.append(chunk)
    finally:
        stream.close()


def _extract_via_pipe(
    zip_path: Path,
    entry: VideoEntry,
    output_audio: Path,
    ffmpeg_bin: str,
    chunk_size: int,
    audio_format: AudioTargetFormat = "opus",
) -> tuple[bool, str]:
    """Intenta extraer el audio enviando el stream del ZIP directo a stdin (pipe:0)."""
    part_audio = output_audio.with_name(f"{output_audio.name}.part")
    container = "wav" if audio_format == "wav" else "ogg"
    cmd = _build_ffmpeg_command(
        ffmpeg_bin,
        "pipe:0",
        part_audio,
        output_format=container,
        audio_format=audio_format,
    )
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    stderr_chunks: list[bytes] = []
    stderr_thread = threading.Thread(
        target=_drain_stream,
        args=(proc.stderr, stderr_chunks),
        daemon=True,
    )
    stderr_thread.start()

    try:
        try:
            assert proc.stdin is not None
            with zipfile.ZipFile(zip_path, "r") as zf:
                with zf.open(entry.zip_member, "r") as src:
                    while True:
                        chunk = src.read(chunk_size)
                        if not chunk:
                            break
                        try:
                            proc.stdin.write(chunk)
                        except (BrokenPipeError, OSError):
                            # ffmpeg cerró stdin anticipadamente (p. ej. moov atom al final).
                            break
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        returncode = proc.wait()
        stderr_thread.join(timeout=5.0)
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

        if returncode == 0 and part_audio.is_file() and part_audio.stat().st_size > 0:
            os.replace(part_audio, output_audio)
            return True, ""

        reason = stderr_text or f"ffmpeg finalizó con código {returncode} sin salida stderr"
        return False, reason
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except (OSError, subprocess.SubprocessError):
                pass
        stderr_thread.join(timeout=5.0)
        _safe_unlink(part_audio)


def _extract_via_tempfile(
    zip_path: Path,
    entry: VideoEntry,
    output_audio: Path,
    ffmpeg_bin: str,
    chunk_size: int,
    temp_dir: Path | None = None,
    pipe_error: str | None = None,
    audio_format: AudioTargetFormat = "opus",
) -> None:
    """Fallback: extrae solo este video a disco temporal, convierte a audio y lo borra."""
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)

    temp_video_path: Path | None = None
    part_audio = output_audio.with_name(f"{output_audio.name}.part")
    container = "wav" if audio_format == "wav" else "ogg"
    try:
        with tempfile.NamedTemporaryFile(
            prefix="clase_tmp_",
            suffix=entry.extension,
            dir=str(temp_dir) if temp_dir is not None else None,
            delete=False,
        ) as tmp_file:
            temp_video_path = Path(tmp_file.name)
            with zipfile.ZipFile(zip_path, "r") as zf:
                with zf.open(entry.zip_member, "r") as src:
                    shutil.copyfileobj(src, tmp_file, length=chunk_size)

        cmd = _build_ffmpeg_command(
            ffmpeg_bin,
            str(temp_video_path),
            part_audio,
            output_format=container,
            audio_format=audio_format,
        )
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )

        stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
        if (
            completed.returncode != 0
            or not part_audio.is_file()
            or part_audio.stat().st_size == 0
        ):
            detail = (
                stderr_text
                or f"ffmpeg finalizó con código {completed.returncode} sin salida stderr"
            )
            message = (
                f"Falló la extracción de audio en modo fallback para '{entry.zip_member}' "
                f"(código {completed.returncode}).\n"
                f"stderr de ffmpeg:\n{detail}"
            )
            if pipe_error:
                message += f"\nstderr previo de pipe:0:\n{pipe_error}"
            raise AudioExtractionError(message)

        os.replace(part_audio, output_audio)
    finally:
        _safe_unlink(part_audio)
        _safe_unlink(temp_video_path)


def _extract_file_with_format(
    video_path: Path,
    output_audio: Path,
    ffmpeg_bin: str,
    audio_format: AudioTargetFormat,
) -> ExtractionResult:
    if not video_path.is_file():
        raise FileNotFoundError(f"No existe el archivo de video: {video_path}")

    output_audio.parent.mkdir(parents=True, exist_ok=True)
    part_audio = output_audio.with_name(f"{output_audio.name}.part")
    container = "wav" if audio_format == "wav" else "ogg"
    started = time.perf_counter()

    try:
        cmd = _build_ffmpeg_command(
            ffmpeg_bin,
            str(video_path),
            part_audio,
            output_format=container,
            audio_format=audio_format,
        )
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )

        stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
        if (
            completed.returncode != 0
            or not part_audio.is_file()
            or part_audio.stat().st_size == 0
        ):
            detail = (
                stderr_text
                or f"ffmpeg finalizó con código {completed.returncode} sin salida stderr"
            )
            raise AudioExtractionError(
                f"Falló la extracción de audio para '{video_path.name}' "
                f"(código {completed.returncode}).\n"
                f"stderr de ffmpeg:\n{detail}"
            )

        os.replace(part_audio, output_audio)
    finally:
        _safe_unlink(part_audio)

    return ExtractionResult(
        audio_path=output_audio,
        method="direct",
        elapsed_seconds=time.perf_counter() - started,
    )


def _extract_zip_with_format(
    zip_path: Path,
    entry: VideoEntry,
    output_audio: Path,
    ffmpeg_bin: str,
    audio_format: AudioTargetFormat,
    temp_dir: Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    on_fallback: Callable[[str, bool], None] | None = None,
) -> ExtractionResult:
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor a 0.")

    output_audio.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    ok, pipe_error = _extract_via_pipe(
        zip_path=zip_path,
        entry=entry,
        output_audio=output_audio,
        ffmpeg_bin=ffmpeg_bin,
        chunk_size=chunk_size,
        audio_format=audio_format,
    )
    if ok:
        return ExtractionResult(
            audio_path=output_audio,
            method="pipe",
            elapsed_seconds=time.perf_counter() - started,
        )

    moov_detected = is_moov_atom_error(pipe_error)
    if on_fallback is not None:
        on_fallback(pipe_error, moov_detected)

    _extract_via_tempfile(
        zip_path=zip_path,
        entry=entry,
        output_audio=output_audio,
        ffmpeg_bin=ffmpeg_bin,
        chunk_size=chunk_size,
        temp_dir=temp_dir,
        pipe_error=pipe_error,
        audio_format=audio_format,
    )
    return ExtractionResult(
        audio_path=output_audio,
        method="fallback",
        elapsed_seconds=time.perf_counter() - started,
        pipe_error=pipe_error,
        moov_atom_fallback=moov_detected,
    )


def extract_audio_from_file(
    video_path: Path,
    output_opus: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> ExtractionResult:
    """Extrae audio Opus (16 kHz mono 32 kbps) directamente desde un video en disco."""
    return _extract_file_with_format(
        video_path=video_path,
        output_audio=output_opus,
        ffmpeg_bin=ffmpeg_bin,
        audio_format="opus",
    )


def extract_audio_to_wav(
    video_path: Path,
    output_wav: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> ExtractionResult:
    """Extrae audio WAV PCM 16 kHz mono (para whisper.cpp) desde un video en disco."""
    return _extract_file_with_format(
        video_path=video_path,
        output_audio=output_wav,
        ffmpeg_bin=ffmpeg_bin,
        audio_format="wav",
    )


def extract_audio_from_zip(
    zip_path: Path,
    entry: VideoEntry,
    output_opus: Path,
    ffmpeg_bin: str = "ffmpeg",
    temp_dir: Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    on_fallback: Callable[[str, bool], None] | None = None,
) -> ExtractionResult:
    """Extrae audio Opus desde un video del ZIP usando pipe:0 y fallback temporal automático."""
    return _extract_zip_with_format(
        zip_path=zip_path,
        entry=entry,
        output_audio=output_opus,
        ffmpeg_bin=ffmpeg_bin,
        audio_format="opus",
        temp_dir=temp_dir,
        chunk_size=chunk_size,
        on_fallback=on_fallback,
    )


def extract_wav_from_zip(
    zip_path: Path,
    entry: VideoEntry,
    output_wav: Path,
    ffmpeg_bin: str = "ffmpeg",
    temp_dir: Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    on_fallback: Callable[[str, bool], None] | None = None,
) -> ExtractionResult:
    """Extrae audio WAV PCM 16 kHz mono desde un ZIP usando pipe:0 y fallback temporal."""
    return _extract_zip_with_format(
        zip_path=zip_path,
        entry=entry,
        output_audio=output_wav,
        ffmpeg_bin=ffmpeg_bin,
        audio_format="wav",
        temp_dir=temp_dir,
        chunk_size=chunk_size,
        on_fallback=on_fallback,
    )
