"""Constantes de estilo y utilidades visuales reutilizables para la GUI."""

from __future__ import annotations

from typing import Any

import customtkinter as ctk

SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
DIMMED_OPTION_COLOR = "#334155"

OUTPUT_HIGHLIGHT_BORDER_COLORS: tuple[str, ...] = (
    "#22c55e",
    "#16a34a",
    "#15803d",
    "#16a34a",
)
OUTPUT_HIGHLIGHT_FG_COLOR = "#1b3a2b"
OUTPUT_HIGHLIGHT_HOVER_COLOR = "#22543d"
OUTPUT_HIGHLIGHT_PULSE_MS = 400

STAGE_STYLES: dict[str, tuple[str, str]] = {
    "idle": ("#2b303b", "#cbd5e1"),
    "running": ("#1d4ed8", "#ffffff"),
    "model": ("#b45309", "#ffffff"),
    "transcribe": ("#0284c7", "#ffffff"),
    "done": ("#15803d", "#ffffff"),
    "stopped": ("#c2410c", "#ffffff"),
    "error": ("#b91c1c", "#ffffff"),
}


def format_bytes(num_bytes: int) -> str:
    """Formatea un tamaño en bytes de forma legible (B, KB, MB, GB, TB)."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def truncate_middle(text: str, max_len: int) -> str:
    """Acorta nombres largos conservando inicio y final (ej. drive-download-...-002.zip)."""
    if len(text) <= max_len or max_len < 7:
        return text
    avail = max_len - 3
    head = (avail + 1) // 2
    tail = avail // 2
    return f"{text[:head]}...{text[-tail:]}"


def set_textbox_value(box: ctk.CTkTextbox, text: str) -> None:
    """Reemplaza el contenido de un CTkTextbox preservando su estado (normal/disabled)."""
    prev_state = str(box.cget("state"))
    box.configure(state="normal")
    box.delete("1.0", "end")
    if text:
        box.insert("1.0", text)
    box.configure(state=prev_state)


def apply_option_menu_dimming(
    default_colors: dict[Any, tuple[Any, Any]],
    dimmed: bool,
) -> None:
    """Atenúa o restaura los colores de CTkOptionMenu deshabilitados en modo Vulkan."""
    for menu, (orig_fg, orig_btn) in default_colors.items():
        if dimmed:
            menu.configure(fg_color=DIMMED_OPTION_COLOR, button_color=DIMMED_OPTION_COLOR)
        else:
            menu.configure(fg_color=orig_fg, button_color=orig_btn)
