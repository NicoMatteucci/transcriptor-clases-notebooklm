"""Manifiesto atómico por clase (.manifest.json) y helpers de estado para GUI/NotebookLM."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

from src.transcriber import (
    DEFAULT_CONTEXT_NOTE,
    format_timestamp_hms,
    write_text_atomic,
)

MANIFEST_FILENAME = ".manifest.json"
MANIFEST_SCHEMA_VERSION = 1
INDEX_FILENAME = "00_INDICE.md"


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


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _format_short_date(iso_str: str) -> str:
    cleaned = iso_str.strip()
    if len(cleaned) >= 16:
        return cleaned[:16].replace("T", " ")
    return cleaned or "—"


def write_notebooklm_index(
    output_dir: Path,
    course_title: str | None = None,
    context_note: str | None = None,
) -> Path:
    """Genera/actualiza atómicamente <output_dir>/transcripts/00_INDICE.md para NotebookLM."""
    transcripts_dir = output_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    index_path = transcripts_dir / INDEX_FILENAME

    manifest = load_manifest(output_dir)
    txt_files = sorted(
        (p for p in transcripts_dir.glob("*.txt") if p.is_file() and p.stat().st_size > 0),
        key=lambda p: p.name.casefold(),
    )

    title = (course_title or "").strip() or output_dir.resolve().name or "Clases Transcritas"
    rows: list[str] = []
    total_duration = 0.0

    for idx, txt_file in enumerate(txt_files, start=1):
        stem = txt_file.stem
        entry = manifest.get(stem)
        display_name = str(entry.get("display_name", stem)) if entry else stem

        dur_val = entry.get("duration_seconds") if entry else None
        if isinstance(dur_val, (int, float)) and dur_val > 0:
            total_duration += float(dur_val)
            dur_str = format_timestamp_hms(float(dur_val))
        else:
            dur_str = "—"

        if entry:
            engine = str(entry.get("engine", "")).strip()
            model = shorten_model_tag(str(entry.get("model", "")).strip())
            motor_str = f"{engine} / {model}" if engine and model else (model or engine or "—")
            rtf_val = entry.get("rtf_total")
            rtf_str = f"{float(rtf_val):.2f}x" if isinstance(rtf_val, (int, float)) else "—"
            lang_str = str(entry.get("language", "—") or "—")
            date_str = _format_short_date(str(entry.get("created_at", "")))
        else:
            motor_str = "—"
            rtf_str = "—"
            lang_str = "—"
            date_str = datetime.fromtimestamp(txt_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M")

        rows.append(
            f"| {idx} | {_escape_md_cell(display_name)} | `{_escape_md_cell(txt_file.name)}` "
            f"| {dur_str} | {_escape_md_cell(motor_str)} | {rtf_str} | {lang_str} | {date_str} |"
        )

    total_dur_str = format_timestamp_hms(total_duration) if total_duration > 0 else "—"
    effective_note = (context_note or "").strip() or DEFAULT_CONTEXT_NOTE
    updated_now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")

    lines: list[str] = [
        f"# Índice de Transcripciones — {title}",
        "",
        f"- **Clases listas:** {len(txt_files)}",
        f"- **Duración acumulada registrada:** {total_dur_str}",
        f"- **Última actualización:** {updated_now}",
        "",
        "## Clases disponibles",
        "",
        "| # | Clase / Tema | Archivo .txt | Duración | Motor / Modelo | RTF | Idioma | Fecha |",
        "| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: |",
    ]
    if rows:
        lines.extend(rows)
    else:
        lines.append("| — | *(Sin transcripciones listas todavía)* | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## Nota de contexto ASR y uso en NotebookLM",
            "",
            f"> {effective_note}",
            "",
            "**Tip para NotebookLM:** subí este archivo `00_INDICE.md` junto con los `.txt` de las "
            "clases como fuentes del cuaderno para consultar rápidamente qué temas cubre cada clase "
            "y pedir siempre citas con timestamp `[HH:MM:SS]`.",
            "",
        ]
    )

    write_text_atomic(index_path, "\n".join(lines))
    return index_path
