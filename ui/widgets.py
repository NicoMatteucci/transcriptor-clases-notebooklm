"""Constantes de estilo y utilidades visuales reutilizables para la GUI."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from pathlib import Path
import sys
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


class HoverTooltip:
    """Tooltip liviano sin robo de foco para widgets CustomTkinter."""

    def __init__(self, widget: Any, text: str, delay_ms: int = 450) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._popup: ctk.CTkToplevel | None = None
        self._destroyed = False

        try:
            self.widget.bind("<Enter>", self._on_enter, add="+")
            self.widget.bind("<Leave>", self._on_leave, add="+")
            self.widget.bind("<ButtonPress>", self._on_leave, add="+")
            self.widget.bind("<Destroy>", self._on_widget_destroy, add="+")
        except Exception:
            pass

    def _on_enter(self, _event: Any = None) -> None:
        if self._destroyed:
            return
        self._cancel_scheduled()
        try:
            self._after_id = self.widget.after(self.delay_ms, self.show)
        except Exception:
            self._after_id = None

    def _on_leave(self, _event: Any = None) -> None:
        self.hide()

    def _on_widget_destroy(self, _event: Any = None) -> None:
        self.destroy()

    def _cancel_scheduled(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def show(self) -> bool:
        """Muestra el tooltip cerca del widget sin robar foco."""
        self._after_id = None
        if self._destroyed:
            return False
        try:
            if not self.widget.winfo_exists():
                return False
        except Exception:
            return False
        if self._popup is not None and self._popup.winfo_exists():
            return True

        try:
            root = self.widget.winfo_toplevel()
            popup = ctk.CTkToplevel(root)
            popup.withdraw()
            popup.overrideredirect(True)
            try:
                popup.attributes("-topmost", True)
            except Exception:
                pass

            frame = ctk.CTkFrame(
                popup,
                fg_color="#0f172a",
                border_width=1,
                border_color="#475569",
                corner_radius=6,
            )
            frame.pack(fill="both", expand=True)
            label = ctk.CTkLabel(
                frame,
                text=self.text,
                font=ctk.CTkFont(size=11),
                text_color="#e2e8f0",
                justify="left",
                wraplength=310,
                padx=8,
                pady=5,
            )
            label.pack()

            popup.update_idletasks()
            req_w = max(120, popup.winfo_reqwidth())
            req_h = max(24, popup.winfo_reqheight())
            wx = self.widget.winfo_rootx()
            wy = self.widget.winfo_rooty()
            wh = self.widget.winfo_height()
            screen_w = max(root.winfo_screenwidth(), 640)
            screen_h = max(root.winfo_screenheight(), 480)

            x = max(8, min(wx + 8, screen_w - req_w - 8))
            y = wy + wh + 6
            if y + req_h > screen_h - 12:
                y = max(8, wy - req_h - 6)

            popup.geometry(f"{req_w}x{req_h}+{x}+{y}")
            popup.deiconify()
            self._popup = popup
            return True
        except Exception:
            self.hide()
            return False

    def hide(self) -> None:
        """Oculta y destruye la ventana flotante del tooltip."""
        self._cancel_scheduled()
        popup = self._popup
        self._popup = None
        if popup is not None:
            try:
                if popup.winfo_exists():
                    popup.destroy()
            except Exception:
                pass

    def destroy(self) -> None:
        """Limpia timers y popup al cerrar la app."""
        self._destroyed = True
        self.hide()


class WindowsFileDropTarget:
    """Receptor nativo de Drag & Drop (WM_DROPFILES vía ctypes x64/x86) en Windows."""

    _GWL_WNDPROC = -4
    _WM_DROPFILES = 0x0233

    def __init__(
        self,
        root: ctk.CTk,
        on_drop: Callable[[list[Path]], None],
    ) -> None:
        self._root = root
        self._on_drop = on_drop
        self._hwnd: int | None = None
        self._orig_wndproc: int | None = None
        self._wndproc_ref: Any = None
        self._user32: Any = None
        self._shell32: Any = None
        self._attached = False

    @property
    def attached(self) -> bool:
        return self._attached

    def attach(self) -> bool:
        """Habilita WM_DROPFILES sobre la ventana principal en Windows; degrada sin error."""
        if sys.platform != "win32" or self._attached:
            return False
        try:
            import ctypes.wintypes as wt

            self._root.update_idletasks()
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            shell32 = ctypes.WinDLL("shell32", use_last_error=True)

            long_ptr = ctypes.c_ssize_t
            wndproc_type = ctypes.WINFUNCTYPE(long_ptr, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

            is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
            set_wnd_long = user32.SetWindowLongPtrW if is_64 else user32.SetWindowLongW
            set_wnd_long.argtypes = [wt.HWND, ctypes.c_int, long_ptr]
            set_wnd_long.restype = long_ptr

            user32.GetParent.argtypes = [wt.HWND]
            user32.GetParent.restype = wt.HWND
            user32.CallWindowProcW.argtypes = [long_ptr, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
            user32.CallWindowProcW.restype = long_ptr

            shell32.DragAcceptFiles.argtypes = [wt.HWND, wt.BOOL]
            shell32.DragAcceptFiles.restype = None
            shell32.DragQueryFileW.argtypes = [wt.HANDLE, wt.UINT, wt.LPWSTR, wt.UINT]
            shell32.DragQueryFileW.restype = wt.UINT
            shell32.DragFinish.argtypes = [wt.HANDLE]
            shell32.DragFinish.restype = None

            inner_hwnd = int(self._root.winfo_id())
            parent_hwnd = int(user32.GetParent(inner_hwnd) or 0)
            hwnd = parent_hwnd if parent_hwnd else inner_hwnd
            if not hwnd:
                return False

            def _wndproc(h: int, msg: int, wparam: int, lparam: int) -> int:
                if msg == self._WM_DROPFILES:
                    hdrop = wt.HANDLE(wparam)
                    dropped: list[Path] = []
                    try:
                        count = int(shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0))
                        for idx in range(count):
                            length = int(shell32.DragQueryFileW(hdrop, idx, None, 0))
                            if length <= 0:
                                continue
                            buf = ctypes.create_unicode_buffer(length + 1)
                            shell32.DragQueryFileW(hdrop, idx, buf, length + 1)
                            if buf.value:
                                dropped.append(Path(buf.value))
                    finally:
                        shell32.DragFinish(hdrop)
                    if dropped:
                        try:
                            self._root.after(0, lambda p=dropped: self._on_drop(p))
                        except Exception:
                            pass
                    return 0
                orig = self._orig_wndproc
                if orig:
                    return int(user32.CallWindowProcW(orig, h, msg, wparam, lparam))
                return 0

            cb = wndproc_type(_wndproc)
            cb_ptr = ctypes.cast(cb, ctypes.c_void_p).value
            if not cb_ptr:
                return False

            orig_proc = int(set_wnd_long(hwnd, self._GWL_WNDPROC, cb_ptr))
            if not orig_proc:
                return False

            shell32.DragAcceptFiles(hwnd, True)
            self._user32 = user32
            self._shell32 = shell32
            self._hwnd = hwnd
            self._orig_wndproc = orig_proc
            self._wndproc_ref = cb
            self._attached = True
            return True
        except Exception:
            self.detach()
            return False

    def detach(self) -> None:
        """Restaura el WNDPROC original antes de destruir la ventana."""
        if not self._attached:
            return
        try:
            if self._shell32 is not None and self._hwnd:
                self._shell32.DragAcceptFiles(self._hwnd, False)
            if self._user32 is not None and self._hwnd and self._orig_wndproc:
                is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
                set_wnd_long = (
                    self._user32.SetWindowLongPtrW if is_64 else self._user32.SetWindowLongW
                )
                set_wnd_long(self._hwnd, self._GWL_WNDPROC, self._orig_wndproc)
        except Exception:
            pass
        finally:
            self._attached = False
            self._hwnd = None
            self._orig_wndproc = None
            self._wndproc_ref = None
