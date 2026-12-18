"""Manifiesto atómico por clase (.manifest.json) y helpers de estado para GUI/NotebookLM."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

MANIFEST_FILENAME = ".manifest.json"
MANIFEST_SCHEMA_VERSION = 1


def get_manifest_path(output_dir: Path) -> Path:
    """Devuelve la ruta de <output_dir>/.manifest.json."""
    return output_dir / MANIFEST_FILENAME


def load_manifest(output_dir: Path) -> dict[str, dict[str, Any]]:
    """Carga <output_dir>/.manifest.json indexado por output_stem; devuelve {} si falta o está corrupto."""
    path = get_manifest_path(output_dir)
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    if not isinstance(parsed, dict):
        return {}

    raw_entries = parsed.get("entries")
    if isinstance(raw_entries, dict):
        return {str(k): v for k, v in raw_entries.items() if isinstance(v, dict)}

    # Compatibilidad con diccionario plano
    return {
        str(k): v
        for k, v in parsed.items()
        if isinstance(v, dict) and k != "version"
    }


def save_manifest(output_dir: Path, entries: dict[str, dict[str, Any]]) -> Path:
    """Guarda <output_dir>/.manifest.json de forma atómica (.tmp + os.replace)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = get_manifest_path(output_dir)
    payload = {
        "version": MANIFEST_SCHEMA_VERSION,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "entries": entries,
    }
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
    return path


def upsert_manifest_entry(
    output_dir: Path,
    output_stem: str,
    entry_data: dict[str, Any],
) -> Path:
    """Actualiza o inserta una entrada por output_stem y guarda atómicamente .manifest.json."""
    entries = load_manifest(output_dir)
    entries[output_stem] = dict(entry_data)
    return save_manifest(output_dir, entries)


def shorten_model_tag(model_name: str) -> str:
    """Acorta nombres largos de modelo para badges compactos (ej. large-v3-turbo-q5_0 -> turbo-q5_0)."""
    cleaned = model_name.strip()
    if cleaned.startswith("ggml-"):
        cleaned = cleaned[5:]
    if cleaned.startswith("large-v3-turbo"):
        cleaned = "turbo" + cleaned[len("large-v3-turbo") :]
    return cleaned


def format_manifest_badge(entry: dict[str, Any] | None) -> str:
    """Genera un tag corto para filas listas (ej. '✓ small · 0.07x' o '✓ lista')."""
    if not entry:
        return "✓ lista"
    raw_model = str(entry.get("model", "")).strip()
    short_model = shorten_model_tag(raw_model) if raw_model else ""
    rtf_val = entry.get("rtf_total")
    rtf_str = ""
    if isinstance(rtf_val, (int, float)) and rtf_val >= 0:
        rtf_str = f"{float(rtf_val):.2f}x"

    if short_model and rtf_str:
        return f"✓ {short_model} · {rtf_str}"
    if short_model:
        return f"✓ {short_model}"
    if rtf_str:
        return f"✓ lista · {rtf_str}"
    return "✓ lista"
