"""Selector multi-select flotante de videos, inspección de entrada y badges."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any
import zipfile

import customtkinter as ctk

from main import collect_input_sources
from src.extractor import build_video_entry_from_file, list_zip_videos
from src.manifest import format_manifest_badge, load_manifest
from ui.widgets import format_bytes, truncate_middle


@dataclass(frozen=True)
class DetectedVideoItem:
    """Metadata de un video detectado al inspeccionar una entrada."""

    basename: str
    display_name: str
    safe_name: str
    source_name: str
    file_size: int


@dataclass(frozen=True)
class InputInspectionResult:
    """Resumen de videos descubiertos al inspeccionar una entrada."""

    input_path: Path
    zip_count: int
    standalone_count: int
    video_basenames: list[str]
    total_bytes: int
    warnings: list[str]
    items: list[DetectedVideoItem] = field(default_factory=list)

    @property
    def video_count(self) -> int:
        return len(self.items) if self.items else len(self.video_basenames)

    def format_summary(self) -> str:
        parts: list[str] = []
        if self.zip_count > 0:
            parts.append(f"{self.zip_count} ZIP(s)")
        if self.standalone_count > 0:
            parts.append(f"{self.standalone_count} video(s) suelto(s)")
        parts.append(f"{self.video_count} video(s) encontrados")
        if self.total_bytes > 0:
            parts.append(format_bytes(self.total_bytes))
        summary = " · ".join(parts)
        if self.warnings:
            summary += f" ({len(self.warnings)} aviso(s))"
        return summary


def get_ready_basenames(
    items: Sequence[DetectedVideoItem],
    output_dir: Path,
) -> set[str]:
    """Devuelve los basenames cuyo <output_dir>/transcripts/<safe_name>.txt ya existe y pesa > 0."""
    transcripts_dir = output_dir / "transcripts"
    ready: set[str] = set()
    for item in items:
        txt_path = transcripts_dir / f"{item.safe_name}.txt"
        try:
            if txt_path.is_file() and txt_path.stat().st_size > 0:
                ready.add(item.basename)
        except OSError:
            continue
    return ready


def format_collapsed_input_summary(
    input_path: str | Path,
    items: Sequence[DetectedVideoItem],
    selected_basenames: set[str] | Sequence[str],
) -> str:
    """Genera un resumen compacto de 1 línea para la cabecera de '1. Entrada'."""
    raw = str(input_path).strip()
    if not raw:
        return "Sin entrada seleccionada"

    src_name = Path(raw).name or raw
    short_src = truncate_middle(src_name, 30)
    total = len(items)
    if total == 0:
        return f"{short_src} · sin videos detectados"

    selected_set = set(selected_basenames)
    selected_items = [item for item in items if item.basename in selected_set]
    sel_count = len(selected_items)
    if sel_count == 1:
        short_title = truncate_middle(selected_items[0].display_name, 26)
        return f"{short_src} · 1/{total}: {short_title}"
    return f"{short_src} · {sel_count}/{total} videos"


def inspect_input_path(path: Path) -> InputInspectionResult:
    """Inspecciona una carpeta, .zip o video suelto y devuelve metadata de los videos."""
    sources = collect_input_sources([path])
    zip_count = 0
    standalone_count = 0
    basenames: list[str] = []
    items: list[DetectedVideoItem] = []
    seen_basenames: set[str] = set()
    used_output_names: dict[str, int] = {}
    total_bytes = 0
    warnings: list[str] = []

    def _register_entry(src_name: str, entry: Any) -> None:
        nonlocal total_bytes
        key = entry.safe_name.casefold()
        count = used_output_names.get(key, 0) + 1
        used_output_names[key] = count
        output_stem = entry.safe_name if count == 1 else f"{entry.safe_name}_{count}"
        total_bytes += entry.file_size
        if entry.basename not in seen_basenames:
            seen_basenames.add(entry.basename)
            basenames.append(entry.basename)
            items.append(
                DetectedVideoItem(
                    basename=entry.basename,
                    display_name=entry.display_name,
                    safe_name=output_stem,
                    source_name=src_name,
                    file_size=entry.file_size,
                )
            )

    for src_path, kind in sources:
        if kind == "zip":
            zip_count += 1
            try:
                videos = list_zip_videos(src_path)
            except (FileNotFoundError, zipfile.BadZipFile, OSError) as exc:
                warnings.append(f"No se pudo leer '{src_path.name}': {exc}")
                continue
            for entry in videos:
                _register_entry(src_path.name, entry)
        else:
            standalone_count += 1
            try:
                entry = build_video_entry_from_file(src_path)
            except (FileNotFoundError, ValueError, OSError) as exc:
                warnings.append(f"No se pudo leer '{src_path.name}': {exc}")
                continue
            _register_entry(src_path.name, entry)

    return InputInspectionResult(
        input_path=path,
        zip_count=zip_count,
        standalone_count=standalone_count,
        video_basenames=basenames,
        total_bytes=total_bytes,
        warnings=warnings,
        items=items,
    )


class VideoPickerMixin:
    """Mixin que encapsula el desplegable multi-select flotante de videos para TranscriberApp."""

    # Declaraciones de atributos provistos por TranscriberApp
    _is_running: bool
    _detected_items: list[DetectedVideoItem]
    _ready_basenames: set[str]
    _manifest_entries: dict[str, dict[str, Any]]
    _video_row_vars: dict[str, ctk.BooleanVar]
    _video_row_frames: dict[str, ctk.CTkFrame]
    _video_row_checkboxes: list[ctk.CTkCheckBox]
    _video_row_badges: dict[str, ctk.CTkLabel]
    _video_row_open_btns: dict[str, ctk.CTkButton]
    _video_picker_popup: ctk.CTkToplevel | None
    _video_picker_scroll: ctk.CTkScrollableFrame | None
    _video_picker_search_entry: ctk.CTkEntry | None
    _video_picker_empty_label: ctk.CTkLabel | None
    _video_picker_footer_var: ctk.StringVar | None
    _video_picker_closed_at: float
    _picker_focus_after_id: str | None
    _last_root_pos: tuple[int, int] | None
    video_picker_btn: ctk.CTkButton
    select_pending_btn: ctk.CTkButton
    video_counter_var: ctk.StringVar
    video_picker_btn_var: ctk.StringVar
    video_filter_var: ctk.StringVar

    def _sync_video_picker_btn_state(self) -> None:
        can_pick = (not self._is_running) and bool(self._detected_items)
        state = "normal" if can_pick else "disabled"
        self.video_picker_btn.configure(state=state)
        self.select_pending_btn.configure(state=state)

    def _rebuild_video_checklist(
        self,
        items: Sequence[DetectedVideoItem],
        placeholder: str | None = None,
    ) -> None:
        self._close_video_picker()
        self._detected_items = list(items)
        self._video_row_vars.clear()
        self._video_row_frames.clear()
        self._video_row_checkboxes.clear()
        self._video_row_badges.clear()
        self._video_row_open_btns.clear()

        if not self._detected_items:
            self._ready_basenames = set()
            self._manifest_entries = {}
            self.video_picker_btn_var.set(
                f"{placeholder or 'Sin videos cargados'}   ▾"
                if placeholder and len(placeholder) <= 44
                else "Sin videos cargados   ▾"
            )
            self._sync_video_picker_btn_state()
            self._update_video_selection_summary()
            return

        out_dir = self._resolve_output_dir_path()  # type: ignore[attr-defined]
        ready = get_ready_basenames(self._detected_items, out_dir)
        self._ready_basenames = ready
        self._manifest_entries = load_manifest(out_dir)
        for item in self._detected_items:
            self._video_row_vars[item.basename] = ctk.BooleanVar(value=True)

        self._sync_video_picker_btn_state()
        self._update_video_selection_summary()

    def _toggle_video_picker(self) -> None:
        if self._video_picker_popup is not None and self._video_picker_popup.winfo_exists():
            self._close_video_picker()
            return
        if (time.monotonic() - self._video_picker_closed_at) < 0.2:
            return
        self._open_video_picker()

    def _open_video_picker(self) -> bool:
        if self._is_running or not self._detected_items:
            return False
        if self._video_picker_popup is not None and self._video_picker_popup.winfo_exists():
            self._video_picker_popup.lift()
            return True

        out_dir = self._resolve_output_dir_path()  # type: ignore[attr-defined]
        ready = get_ready_basenames(self._detected_items, out_dir)
        self._ready_basenames = ready
        self._manifest_entries = load_manifest(out_dir)
        multi_source = len({item.source_name for item in self._detected_items}) > 1

        popup = ctk.CTkToplevel(self)  # type: ignore[arg-type]
        popup.withdraw()
        popup.overrideredirect(True)
        popup.transient(self)  # type: ignore[arg-type]
        popup.configure(fg_color="#0f172a")
        self._video_picker_popup = popup

        shell = ctk.CTkFrame(
            popup,
            fg_color="#111827",
            border_width=1,
            border_color="#475569",
            corner_radius=8,
        )
        shell.pack(fill="both", expand=True)
        shell.grid_columnconfigure(0, weight=1)
        shell.grid_rowconfigure(2, weight=1)

        # Row 0: Header toolbar (counter + Todos / Ninguno / Solo pendientes)
        top_bar = ctk.CTkFrame(shell, fg_color="transparent")
        top_bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 4))
        top_bar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            top_bar,
            textvariable=self.video_counter_var,
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#e2e8f0",
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))

        ctk.CTkButton(
            top_bar,
            text="Todos",
            width=60,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._select_all_videos,
        ).grid(row=0, column=1, padx=(0, 4))

        ctk.CTkButton(
            top_bar,
            text="Ninguno",
            width=68,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._select_no_videos,
        ).grid(row=0, column=2, padx=(0, 4))

        ctk.CTkButton(
            top_bar,
            text="Solo pendientes",
            width=108,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._select_pending_videos,
        ).grid(row=0, column=3)

        # Row 1: Live search box
        search_row = ctk.CTkFrame(shell, fg_color="transparent")
        search_row.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 4))
        search_row.grid_columnconfigure(0, weight=1)

        self.video_filter_var.set("")
        search_entry = ctk.CTkEntry(
            search_row,
            textvariable=self.video_filter_var,
            placeholder_text="Filtrar videos por nombre...",
            height=26,
            font=ctk.CTkFont(size=11),
        )
        search_entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        search_entry.bind("<Escape>", lambda _e: self._close_video_picker())
        self._video_picker_search_entry = search_entry

        ctk.CTkButton(
            search_row,
            text="✕",
            width=26,
            height=26,
            font=ctk.CTkFont(size=11),
            fg_color="#334155",
            hover_color="#475569",
            command=lambda: self.video_filter_var.set(""),
        ).grid(row=0, column=1)

        # Compute smart screen-clamped position before sizing the scrollable frame
        self.update_idletasks()  # type: ignore[attr-defined]
        btn_x = self.video_picker_btn.winfo_rootx()
        btn_y = self.video_picker_btn.winfo_rooty()
        btn_w = self.video_picker_btn.winfo_width()
        btn_h = self.video_picker_btn.winfo_height()
        screen_w = max(self.winfo_screenwidth(), 640)  # type: ignore[attr-defined]
        screen_h = max(self.winfo_screenheight(), 480)  # type: ignore[attr-defined]

        pop_w = min(max(btn_w, 520), max(520, screen_w - 24))
        desired_h = 376
        space_below = screen_h - (btn_y + btn_h) - 16
        space_above = btn_y - 16

        if space_below >= 240:
            pop_h = min(desired_h, space_below)
            pop_y = btn_y + btn_h + 2
        elif space_above >= space_below:
            pop_h = min(desired_h, max(200, space_above))
            pop_y = max(8, btn_y - pop_h - 2)
        else:
            pop_h = min(desired_h, max(180, space_below))
            pop_y = btn_y + btn_h + 2
        pop_x = max(8, min(btn_x, screen_w - pop_w - 8))
        scroll_h = max(120, min(260, pop_h - 118))

        # Row 2: Scrollable checkboxes list
        scroll = ctk.CTkScrollableFrame(
            shell,
            height=scroll_h,
            fg_color="#0b1220",
            corner_radius=6,
        )
        scroll.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 6))
        scroll.grid_columnconfigure(0, weight=1)
        self._video_picker_scroll = scroll

        self._video_row_frames.clear()
        self._video_row_checkboxes.clear()
        self._video_row_badges.clear()
        self._video_row_open_btns.clear()

        for idx, item in enumerate(self._detected_items):
            var = self._video_row_vars.get(item.basename)
            if var is None:
                var = ctk.BooleanVar(value=True)
                self._video_row_vars[item.basename] = var

            row_frame = ctk.CTkFrame(scroll, fg_color="transparent")
            row_frame.grid(row=idx, column=0, sticky="ew", padx=4, pady=1)
            row_frame.grid_columnconfigure(0, weight=1)

            size_str = format_bytes(item.file_size)
            if multi_source:
                short_src = truncate_middle(item.source_name, 22)
                cb_text = f"{item.basename}  ({size_str} · {short_src})"
            else:
                cb_text = f"{item.basename}  ({size_str})"

            cb = ctk.CTkCheckBox(
                row_frame,
                text=cb_text,
                variable=var,
                font=ctk.CTkFont(size=11),
                checkbox_width=16,
                checkbox_height=16,
                command=self._on_video_checkbox_toggled,
            )
            cb.grid(row=0, column=0, sticky="w", padx=(2, 6))

            is_ready = item.basename in ready
            badge_text = (
                format_manifest_badge(self._manifest_entries.get(item.safe_name))
                if is_ready
                else ""
            )
            badge = ctk.CTkLabel(
                row_frame,
                text=badge_text,
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color="#4ade80",
                anchor="e",
                height=20,
            )
            badge.grid(row=0, column=1, sticky="e", padx=(4, 4))

            open_btn = ctk.CTkButton(
                row_frame,
                text="Abrir .txt",
                width=58,
                height=20,
                font=ctk.CTkFont(size=10),
                fg_color="#1e293b",
                hover_color="#334155",
                command=lambda it=item: self._open_transcript_file(it),  # type: ignore[misc]
            )
            if is_ready:
                open_btn.grid(row=0, column=2, sticky="e", padx=(2, 4))

            self._video_row_frames[item.basename] = row_frame
            self._video_row_checkboxes.append(cb)
            self._video_row_badges[item.basename] = badge
            self._video_row_open_btns[item.basename] = open_btn

        self._video_picker_empty_label = ctk.CTkLabel(
            scroll,
            text="Ningún video coincide con el filtro.",
            font=ctk.CTkFont(size=11),
            text_color="#64748b",
            anchor="w",
        )

        # Row 3: Footer with hint + Listo button
        footer = ctk.CTkFrame(shell, fg_color="transparent")
        footer.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 8))
        footer.grid_columnconfigure(0, weight=1)

        footer_var = ctk.StringVar(value="Esc para cerrar")
        self._video_picker_footer_var = footer_var
        ctk.CTkLabel(
            footer,
            textvariable=footer_var,
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            footer,
            text="Listo",
            width=88,
            height=26,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            command=self._close_video_picker,
        ).grid(row=0, column=1, sticky="e")

        popup.geometry(f"{pop_w}x{pop_h}+{pop_x}+{pop_y}")
        popup.deiconify()
        popup.lift()
        popup.focus_set()

        self._last_root_pos = (self.winfo_rootx(), self.winfo_rooty())  # type: ignore[attr-defined]
        popup.bind("<Escape>", lambda _e: self._close_video_picker())
        popup.bind("<FocusOut>", lambda _e: self._schedule_picker_focus_check())
        self._update_video_selection_summary()
        return True

    def _schedule_picker_focus_check(self) -> None:
        if self._picker_focus_after_id is not None:
            try:
                self.after_cancel(self._picker_focus_after_id)  # type: ignore[attr-defined]
            except Exception:
                pass
        self._picker_focus_after_id = self.after(120, self._check_picker_focus)  # type: ignore[attr-defined]

    def _check_picker_focus(self) -> None:
        self._picker_focus_after_id = None
        popup = self._video_picker_popup
        if popup is None or not popup.winfo_exists():
            return
        try:
            focused = self.focus_get()  # type: ignore[attr-defined]
        except Exception:
            focused = None
        if focused is not None and str(focused).startswith(str(popup)):
            return
        try:
            px, py = self.winfo_pointerxy()  # type: ignore[attr-defined]
            bx = self.video_picker_btn.winfo_rootx()
            by = self.video_picker_btn.winfo_rooty()
            bw = self.video_picker_btn.winfo_width()
            bh = self.video_picker_btn.winfo_height()
            if bx <= px <= (bx + bw) and by <= py <= (by + bh):
                return
        except Exception:
            pass
        self._close_video_picker()

    def _on_root_configure(self, event: Any) -> None:
        if event.widget is not self:
            return
        if self._video_picker_popup is None or not self._video_picker_popup.winfo_exists():
            return
        new_pos = (self.winfo_rootx(), self.winfo_rooty())  # type: ignore[attr-defined]
        if self._last_root_pos is not None and new_pos != self._last_root_pos:
            self._close_video_picker()

    def _on_root_unmap(self, event: Any) -> None:
        if event.widget is not self:
            return
        if self._video_picker_popup is not None and self._video_picker_popup.winfo_exists():
            self._close_video_picker()

    def _close_video_picker(self) -> None:
        if self._picker_focus_after_id is not None:
            try:
                self.after_cancel(self._picker_focus_after_id)  # type: ignore[attr-defined]
            except Exception:
                pass
            self._picker_focus_after_id = None

        popup = self._video_picker_popup
        self._video_picker_popup = None
        self._video_picker_scroll = None
        self._video_picker_search_entry = None
        self._video_picker_empty_label = None
        self._video_picker_footer_var = None
        self._video_row_frames.clear()
        self._video_row_checkboxes.clear()
        self._video_row_badges.clear()
        self._video_row_open_btns.clear()
        self._last_root_pos = None

        if popup is not None:
            self._video_picker_closed_at = time.monotonic()
            try:
                if popup.winfo_exists():
                    popup.destroy()
            except Exception:
                pass

    def _apply_video_filter(self) -> None:
        if self._video_picker_popup is None or not self._video_picker_popup.winfo_exists():
            return
        query = self.video_filter_var.get().strip().casefold()
        visible_count = 0
        for idx, item in enumerate(self._detected_items):
            row_frame = self._video_row_frames.get(item.basename)
            if row_frame is None:
                continue
            matches = (
                not query
                or query in item.basename.casefold()
                or query in item.source_name.casefold()
            )
            if matches:
                row_frame.grid(row=idx, column=0, sticky="ew", padx=4, pady=1)
                visible_count += 1
            else:
                row_frame.grid_forget()

        if self._video_picker_empty_label is not None:
            if visible_count == 0 and self._detected_items:
                self._video_picker_empty_label.grid(row=0, column=0, sticky="w", padx=8, pady=12)
            else:
                self._video_picker_empty_label.grid_forget()

        if self._video_picker_footer_var is not None:
            if query:
                self._video_picker_footer_var.set(
                    f"Mostrando {visible_count} de {len(self._detected_items)} · Esc para cerrar"
                )
            else:
                self._video_picker_footer_var.set("Esc para cerrar")

    def _get_selected_basenames(self) -> list[str]:
        selected: list[str] = []
        for item in self._detected_items:
            var = self._video_row_vars.get(item.basename)
            if var is not None and bool(var.get()):
                selected.append(item.basename)
        return selected

    def _on_video_checkbox_toggled(self) -> None:
        self._update_video_selection_summary()

    def _select_all_videos(self) -> None:
        for var in self._video_row_vars.values():
            var.set(True)
        self._update_video_selection_summary()

    def _select_no_videos(self) -> None:
        for var in self._video_row_vars.values():
            var.set(False)
        self._update_video_selection_summary()

    def _apply_ready_row_indicators(self) -> None:
        items_by_basename = {item.basename: item for item in self._detected_items}
        for basename, badge in self._video_row_badges.items():
            is_ready = basename in self._ready_basenames
            item = items_by_basename.get(basename)
            if is_ready and item is not None:
                badge.configure(
                    text=format_manifest_badge(self._manifest_entries.get(item.safe_name))
                )
            else:
                badge.configure(text="")
            open_btn = self._video_row_open_btns.get(basename)
            if open_btn is not None:
                if is_ready:
                    open_btn.grid(row=0, column=2, sticky="e", padx=(2, 4))
                else:
                    open_btn.grid_forget()

    def _select_pending_videos(self) -> None:
        out_dir = self._resolve_output_dir_path()  # type: ignore[attr-defined]
        ready = get_ready_basenames(self._detected_items, out_dir)
        self._ready_basenames = ready
        self._manifest_entries = load_manifest(out_dir)
        self._apply_ready_row_indicators()
        for basename, var in self._video_row_vars.items():
            var.set(basename not in ready)
        self._update_video_selection_summary()

    def _refresh_ready_badges(self) -> None:
        out_dir = self._resolve_output_dir_path()  # type: ignore[attr-defined]
        ready = get_ready_basenames(self._detected_items, out_dir)
        self._ready_basenames = ready
        self._manifest_entries = load_manifest(out_dir)
        self._apply_ready_row_indicators()
        self._update_video_selection_summary()

    def _update_video_selection_summary(self) -> None:
        total = len(self._detected_items)
        selected = self._get_selected_basenames()
        sel_count = len(selected)
        ready_count = len(self._ready_basenames)
        if total == 0:
            self.video_counter_var.set("0 / 0 seleccionados")
            self.video_picker_btn_var.set("Sin videos cargados   ▾")
        else:
            ready_label = "ya lista" if ready_count == 1 else "ya listas"
            counter = f"{sel_count} / {total} seleccionados"
            if ready_count > 0:
                counter += f" · {ready_count} {ready_label}"
            self.video_counter_var.set(counter)

            if sel_count == 1:
                short_name = truncate_middle(selected[0], 38)
                btn_text = f"1 / {total} video seleccionado: {short_name}"
            else:
                btn_text = f"{sel_count} / {total} videos seleccionados"
            if ready_count > 0:
                btn_text += f" ({ready_count} {ready_label})"
            self.video_picker_btn_var.set(f"{btn_text}   ▾")
        self._refresh_collapsed_summaries()  # type: ignore[attr-defined]
