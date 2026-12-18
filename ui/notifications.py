"""Notificaciones y avisos sonoros al finalizar un lote de transcripción."""

from __future__ import annotations


def notify_batch_complete(
    title: str,
    message: str,
    *,
    is_error: bool = False,
    enabled: bool = True,
) -> bool:
    """Emite notificación/sonido al terminar una corrida (se completa en Fase 6)."""
    _ = (title, message, is_error, enabled)
    return False
