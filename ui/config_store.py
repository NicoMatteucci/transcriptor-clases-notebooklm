"""Persistencia validada de configuración de la GUI (config.json)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_CONFIG_FILENAME = "config.json"


def get_default_config_path(project_dir: Path) -> Path:
    """Devuelve la ruta por defecto de config.json en la raíz del proyecto."""
    return project_dir / DEFAULT_CONFIG_FILENAME


def load_gui_config(config_path: Path) -> tuple[dict[str, Any], str | None]:
    """Carga config.json si existe (se implementa completamente en Fase 3)."""
    _ = config_path
    return {}, None


def save_gui_config(config_path: Path, data: dict[str, Any]) -> None:
    """Guarda config.json de forma atómica (se implementa completamente en Fase 3)."""
    _ = (config_path, data)
