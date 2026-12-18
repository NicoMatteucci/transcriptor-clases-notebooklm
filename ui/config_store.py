"""Persistencia validada y atómica de configuración de la GUI (config.json)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

DEFAULT_CONFIG_FILENAME = "config.json"
CONFIG_SCHEMA_VERSION = 1

_GEOMETRY_RE = re.compile(r"^(\d{3,5})x(\d{3,5})(?:([+-]\d+)([+-]\d+))?$")

_STRING_KEYS: tuple[str, ...] = (
    "input_path",
    "output_dir",
    "mode",
    "preset",
    "model",
    "device",
    "compute_type",
    "lang",
    "cpu_threads",
    "num_workers",
    "beam_size",
    "batch_size",
    "vad_min_silence_ms",
    "vad_speech_pad_ms",
    "whisper_cpp_bin",
    "whisper_cpp_model",
    "vk_vad_model",
    "best_of",
    "timestamp_mode",
    "timestamp_interval",
    "limit",
    "geometry",
)

_BOOL_KEYS: tuple[str, ...] = (
    "no_condition_on_previous_text",
    "vad",
    "sns",
    "nfa",
    "disable_coopmat",
    "disable_f16",
    "srt",
    "keep_audio",
    "auto_collapse",
    "clean_asr_loops",
    "generate_index",
    "notify_on_finish",
    "include_context_note",
    "zoomed",
)

_OPTIONAL_EXISTING_PATHS: tuple[str, ...] = (
    "input_path",
    "whisper_cpp_bin",
    "whisper_cpp_model",
    "vk_vad_model",
)


def get_default_config_path(project_dir: Path) -> Path:
    """Devuelve la ruta por defecto de config.json en la raíz del proyecto."""
    return project_dir / DEFAULT_CONFIG_FILENAME


def is_valid_geometry_string(value: str) -> bool:
    """Valida una cadena de geometría Tk (ej. '1120x820+100+80' o '1120x820')."""
    match = _GEOMETRY_RE.match(value.strip())
    if not match:
        return False
    width = int(match.group(1))
    height = int(match.group(2))
    return 640 <= width <= 10000 and 480 <= height <= 10000


def sanitize_loaded_config(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Filtra y valida tipos/rutas de un diccionario cargado desde config.json."""
    cleaned: dict[str, Any] = {}
    warnings: list[str] = []

    for key in _STRING_KEYS:
        if key not in raw:
            continue
        val = raw[key]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            val = str(int(val))
        if not isinstance(val, str):
            continue
        text = val.strip()
        if key == "geometry":
            if text and is_valid_geometry_string(text):
                cleaned[key] = text
            continue
        cleaned[key] = text

    for key in _BOOL_KEYS:
        if key in raw and isinstance(raw[key], bool):
            cleaned[key] = raw[key]

    for path_key in _OPTIONAL_EXISTING_PATHS:
        saved_path = cleaned.get(path_key, "")
        if saved_path and not Path(saved_path).exists():
            warnings.append(
                f"La ruta guardada para '{path_key}' ya no existe ({saved_path}); se omitió."
            )
            cleaned[path_key] = ""

    return cleaned, warnings


def load_gui_config(config_path: Path) -> tuple[dict[str, Any], list[str]]:
    """Carga y valida config.json tolerando ausencia, corrupción o rutas eliminadas."""
    if not config_path.is_file():
        return {}, []
    try:
        raw_text = config_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        return (
            {},
            [f"No se pudo leer '{config_path.name}' ({exc}); se usarán valores por defecto."],
        )

    if not isinstance(parsed, dict):
        return (
            {},
            [f"Formato inválido en '{config_path.name}'; se usarán valores por defecto."],
        )

    return sanitize_loaded_config(parsed)


def save_gui_config(config_path: Path, data: dict[str, Any]) -> None:
    """Guarda config.json de forma atómica (.tmp + os.replace)."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"version": CONFIG_SCHEMA_VERSION, **data}
    tmp_path = config_path.with_name(f"{config_path.name}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, config_path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
