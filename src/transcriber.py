"""Transcripción local con faster-whisper (secuencial o batched) y formateo para NotebookLM."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import inspect
import os
from pathlib import Path
import time
from typing import Any, Literal

TimestampMode = Literal["block", "line"]

DEFAULT_CPU_THREADS = 10
DEFAULT_NUM_WORKERS = 1
DEFAULT_CPU_BEAM_SIZE = 2
DEFAULT_CUDA_BEAM_SIZE = 5
DEFAULT_CPU_MODEL = "medium"
DEFAULT_CUDA_MODEL = "large-v3"
DEFAULT_VAD_MIN_SILENCE_MS = 600
DEFAULT_VAD_SPEECH_PAD_MS = 200
DEFAULT_BATCH_SIZE = 0

DEFAULT_ELECTRONICA_PROMPT = (
    "Electrónica Aplicada I (UTN), español. Schilling, Giacoletto, Kirchhoff, "
    "Thévenin, lazo abierto, realimentación, recta de carga, contrafase, "
    "senoidal, monoetapas, amplificador diferencial, BJT, MOSFET, espejo de "
    "corriente, carga activa, Widlar, Wilson, Darlington, cascode, AOP, LM741, "
    "CMRR, RRMC, hie, hib, hfe, hre, hoe, V1, V2, Vo1, Vo2, Vd, Va, VCC, VEE, "
    "VBE, VGS, ICQ, RC, 2*RE, Avd, Avc, gm, ro, rpi, milivolt, mV, uV, mA, "
    "uA, kHz, MHz, dB."
)

DEFAULT_CONTEXT_NOTE = (
    "Contexto: Clase universitaria de Electrónica Aplicada I (UTN). "
    "Nota: Transcripción automática (ASR); puede contener errores fonéticos u "
    "ortográficos en siglas, subíndices, unidades o fórmulas (ej.: '12 Re' por "
    "2*RE, 'BO1/BO2' por Vo1/Vo2, 'HIV/HIL/HF' por hib/hie/hfe, 'mb' por mV, "
    "'yacoleto' por Giacoletto). Interpretar por contexto técnico y contrastar "
    "ecuaciones con los apuntes de la cátedra."
)


@dataclass(frozen=True)
class RuntimeConfig:
    """Configuración efectiva de hardware, hilos, batching y modelo para faster-whisper."""

    device: str
    compute_type: str
    model_name: str
    cuda_available: bool
    cpu_threads: int = DEFAULT_CPU_THREADS
    num_workers: int = DEFAULT_NUM_WORKERS
    beam_size: int = DEFAULT_CPU_BEAM_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE


@dataclass(frozen=True)
class TranscriptSegment:
    """Segmento transcrito con tiempos de inicio y fin en segundos."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    """Resultado completo de la transcripción de una clase."""

    segments: list[TranscriptSegment]
    language: str
    language_probability: float
    duration: float
    elapsed_seconds: float

    @property
    def rtf(self) -> float | None:
        """Real-Time Factor (tiempo_transcripción / duración_audio), o None si no hay duración."""
        if self.duration <= 0:
            return None
        return self.elapsed_seconds / self.duration


def build_vad_parameters(
    min_silence_ms: int = DEFAULT_VAD_MIN_SILENCE_MS,
    speech_pad_ms: int = DEFAULT_VAD_SPEECH_PAD_MS,
) -> dict[str, int]:
    """Construye y valida el diccionario vad_parameters para faster-whisper."""
    if min_silence_ms < 0:
        raise ValueError("min_silence_ms debe ser mayor o igual a 0.")
    if speech_pad_ms < 0:
        raise ValueError("speech_pad_ms debe ser mayor o igual a 0.")
    return {
        "min_silence_duration_ms": min_silence_ms,
        "speech_pad_ms": speech_pad_ms,
    }


def detect_cuda_available() -> bool:
    """Detecta si CTranslate2 dispone de al menos una GPU CUDA."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def resolve_runtime_config(
    device: str = "auto",
    compute_type: str = "auto",
    model: str | None = None,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    num_workers: int = DEFAULT_NUM_WORKERS,
    beam_size: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> RuntimeConfig:
    """Resuelve configuración priorizando CPU int8 cuando no hay GPU CUDA disponible."""
    if cpu_threads < 0:
        raise ValueError("cpu_threads debe ser >= 0 (0 deja que CTranslate2 decida).")
    if num_workers <= 0:
        raise ValueError("num_workers debe ser mayor a 0.")
    if beam_size is not None and beam_size <= 0:
        raise ValueError("beam_size debe ser mayor a 0.")
    if batch_size < 0:
        raise ValueError("batch_size debe ser mayor o igual a 0.")

    cuda_available = detect_cuda_available()

    if device == "auto":
        resolved_device = "cuda" if cuda_available else "cpu"
    else:
        resolved_device = device

    if compute_type == "auto":
        resolved_compute = "float16" if resolved_device == "cuda" else "int8"
    else:
        resolved_compute = compute_type

    if model is not None:
        resolved_model = model
    else:
        resolved_model = DEFAULT_CUDA_MODEL if resolved_device == "cuda" else DEFAULT_CPU_MODEL

    if beam_size is not None:
        resolved_beam_size = beam_size
    else:
        resolved_beam_size = (
            DEFAULT_CUDA_BEAM_SIZE if resolved_device == "cuda" else DEFAULT_CPU_BEAM_SIZE
        )

    return RuntimeConfig(
        device=resolved_device,
        compute_type=resolved_compute,
        model_name=resolved_model,
        cuda_available=cuda_available,
        cpu_threads=cpu_threads,
        num_workers=num_workers,
        beam_size=resolved_beam_size,
        batch_size=batch_size,
    )


def format_timestamp_hms(seconds: float) -> str:
    """Formatea segundos como HH:MM:SS."""
    total_seconds = max(0, int(seconds))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_timestamp_srt(seconds: float) -> str:
    """Formatea segundos como HH:MM:SS,mmm para archivos SRT."""
    total_ms = max(0, round(seconds * 1000))
    total_seconds, ms = divmod(total_ms, 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_transcript_txt(
    title: str,
    result: TranscriptionResult,
    timestamp_mode: TimestampMode = "block",
    timestamp_interval: int = 60,
    context_note: str | None = None,
) -> str:
    """Genera el texto limpio con encabezado, nota de contexto opcional y timestamps."""
    if timestamp_interval <= 0:
        raise ValueError("timestamp_interval debe ser mayor a 0.")

    confidence_pct = result.language_probability * 100.0
    lines: list[str] = [
        f"# {title}",
        f"Idioma detectado: {result.language} ({confidence_pct:.1f}%)",
        "",
    ]

    cleaned_note = context_note.strip() if context_note else ""
    if cleaned_note:
        lines.append(cleaned_note)
        lines.append("")

    if not result.segments:
        lines.append("(Sin contenido de voz detectado)")
        return "\n".join(lines) + "\n"

    if timestamp_mode == "line":
        for seg in result.segments:
            ts = format_timestamp_hms(seg.start)
            lines.append(f"[{ts}] {seg.text}")
        return "\n".join(lines) + "\n"

    if timestamp_mode == "block":
        blocks: list[str] = []
        current_texts: list[str] = []
        block_start: float | None = None

        for seg in result.segments:
            if block_start is None:
                block_start = seg.start
                current_texts = [seg.text]
                continue

            if (seg.start - block_start) >= timestamp_interval:
                ts = format_timestamp_hms(block_start)
                blocks.append(f"[{ts}]\n{' '.join(current_texts)}")
                block_start = seg.start
                current_texts = [seg.text]
            else:
                current_texts.append(seg.text)

        if block_start is not None and current_texts:
            ts = format_timestamp_hms(block_start)
            blocks.append(f"[{ts}]\n{' '.join(current_texts)}")

        lines.append("\n\n".join(blocks))
        return "\n".join(lines) + "\n"

    raise ValueError(f"Modo de timestamp no soportado: {timestamp_mode}")


def format_transcript_srt(segments: Sequence[TranscriptSegment]) -> str:
    """Genera contenido estándar en formato SubRip (.srt)."""
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start_ts = format_timestamp_srt(seg.start)
        end_ts = format_timestamp_srt(max(seg.end, seg.start))
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{seg.text}")
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def write_text_atomic(path: Path, content: str) -> None:
    """Escribe un archivo de texto UTF-8 de forma atómica para soportar reanudación segura."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _filter_supported_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filtra argumentos por la firma real del callable para evitar TypeError entre versiones."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


class WhisperTranscriber:
    """Encapsula faster-whisper (WhisperModel secuencial o BatchedInferencePipeline)."""

    def __init__(self, runtime: RuntimeConfig) -> None:
        from faster_whisper import WhisperModel

        self.runtime = runtime
        self._model = WhisperModel(
            runtime.model_name,
            device=runtime.device,
            compute_type=runtime.compute_type,
            cpu_threads=runtime.cpu_threads,
            num_workers=runtime.num_workers,
        )
        self._batched_pipeline: Any | None = None

    def _get_batched_pipeline(self) -> Any:
        if self._batched_pipeline is None:
            from faster_whisper import BatchedInferencePipeline

            self._batched_pipeline = BatchedInferencePipeline(model=self._model)
        return self._batched_pipeline

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = "es",
        beam_size: int | None = None,
        batch_size: int | None = None,
        vad_filter: bool = True,
        vad_min_silence_ms: int = DEFAULT_VAD_MIN_SILENCE_MS,
        vad_speech_pad_ms: int = DEFAULT_VAD_SPEECH_PAD_MS,
        condition_on_previous_text: bool = True,
        initial_prompt: str | None = None,
        progress_callback: Callable[[float, float], None] | None = None,
    ) -> TranscriptionResult:
        """Transcribe un archivo de audio y devuelve los segmentos y metadatos."""
        effective_beam_size = self.runtime.beam_size if beam_size is None else beam_size
        effective_batch_size = self.runtime.batch_size if batch_size is None else batch_size
        vad_parameters = (
            build_vad_parameters(
                min_silence_ms=vad_min_silence_ms,
                speech_pad_ms=vad_speech_pad_ms,
            )
            if vad_filter
            else None
        )
        cleaned_prompt = initial_prompt.strip() if initial_prompt else ""

        call_kwargs: dict[str, Any] = {
            "language": language,
            "beam_size": effective_beam_size,
            "vad_filter": vad_filter,
            "vad_parameters": vad_parameters,
            "condition_on_previous_text": condition_on_previous_text,
        }
        if cleaned_prompt:
            call_kwargs["initial_prompt"] = cleaned_prompt

        started = time.perf_counter()
        if effective_batch_size >= 2:
            pipeline = self._get_batched_pipeline()
            call_kwargs["batch_size"] = effective_batch_size
            filtered = _filter_supported_kwargs(pipeline.transcribe, call_kwargs)
            segments_iter, info = pipeline.transcribe(str(audio_path), **filtered)
        else:
            filtered = _filter_supported_kwargs(self._model.transcribe, call_kwargs)
            segments_iter, info = self._model.transcribe(str(audio_path), **filtered)

        duration = float(getattr(info, "duration", 0.0) or 0.0)
        collected: list[TranscriptSegment] = []

        for raw_seg in segments_iter:
            text = raw_seg.text.strip()
            if text:
                collected.append(
                    TranscriptSegment(
                        start=float(raw_seg.start),
                        end=float(raw_seg.end),
                        text=text,
                    )
                )
            if progress_callback is not None:
                progress_callback(float(raw_seg.end), duration)

        return TranscriptionResult(
            segments=collected,
            language=str(info.language),
            language_probability=float(info.language_probability),
            duration=duration,
            elapsed_seconds=time.perf_counter() - started,
        )
