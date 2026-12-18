"""Post-filtro puro y opcional para limpiar bucles y rachas degeneradas de ASR."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

from src.transcriber import TranscriptSegment

# 15 o más repeticiones seguidas de una misma letra Unicode (nunca dígitos ni operadores)
_CHAR_RUN_RE = re.compile(r"([^\W\d_])\1{14,}", re.IGNORECASE | re.UNICODE)

# Palabra o frase corta (1 a 4 palabras iniciando en letra) repetida >= 6 veces seguidas
_PHRASE_LOOP_RE = re.compile(
    r"(?P<unit>(?:[^\W\d_][\w']*)"
    r"(?:[\s]+[^\W\d_][\w']*){0,3})"
    r"(?:[\s,;.!?-]+(?P=unit)){5,}",
    re.IGNORECASE | re.UNICODE,
)

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_NORM_SEG_RE = re.compile(r"[^\w]+", re.UNICODE)


@dataclass(frozen=True)
class AsrCleanupStats:
    """Resumen de correcciones aplicadas por clean_asr_repetitions."""

    segments_modified: int = 0
    segments_dropped: int = 0
    char_runs_cleaned: int = 0
    phrase_loops_cleaned: int = 0

    @property
    def total_fixes(self) -> int:
        return self.char_runs_cleaned + self.phrase_loops_cleaned


def _clean_single_text(text: str) -> tuple[str | None, int, int]:
    """Limpia rachas de caracteres y bucles de frases en un segmento individual."""
    char_runs = 0
    phrase_loops = 0
    current = text.strip()
    if not current:
        return None, 0, 0

    def _replace_char_run(_match: re.Match[str]) -> str:
        nonlocal char_runs
        char_runs += 1
        return " "

    current = _CHAR_RUN_RE.sub(_replace_char_run, current)
    if char_runs > 0:
        current = _WHITESPACE_RE.sub(" ", current).strip()
        if not _WORD_RE.search(current):
            return None, char_runs, phrase_loops
    else:
        current = current.strip()

    def _replace_phrase_loop(match: re.Match[str]) -> str:
        nonlocal phrase_loops
        phrase_loops += 1
        unit = match.group("unit").strip()
        return f"{unit}, {unit.lower()} [repetición ASR omitida]"

    current = _PHRASE_LOOP_RE.sub(_replace_phrase_loop, current)
    if phrase_loops > 0:
        current = _WHITESPACE_RE.sub(" ", current).strip()
    if not _WORD_RE.search(current):
        return None, char_runs, phrase_loops

    return current, char_runs, phrase_loops


def _normalize_segment_for_loop(text: str) -> str:
    """Normaliza un texto corto para detectar bucles idénticos entre segmentos seguidos."""
    tokens = [tok for tok in _NORM_SEG_RE.split(text.casefold()) if tok]
    if not tokens or len(tokens) > 4:
        return ""
    if not any(ch.isalpha() for ch in tokens[0]):
        return ""
    return " ".join(tokens)


def clean_asr_repetitions(
    segments: Sequence[TranscriptSegment],
) -> tuple[list[TranscriptSegment], AsrCleanupStats]:
    """Limpia bucles degenerados de ASR sin alterar expresiones normales ni fórmulas."""
    cleaned_list: list[TranscriptSegment] = []
    segments_modified = 0
    segments_dropped = 0
    char_runs_cleaned = 0
    phrase_loops_cleaned = 0

    # 1) Limpieza intra-segmento
    intermediate: list[TranscriptSegment] = []
    for seg in segments:
        new_text, c_runs, p_loops = _clean_single_text(seg.text)
        char_runs_cleaned += c_runs
        phrase_loops_cleaned += p_loops
        if new_text is None:
            if c_runs > 0 or p_loops > 0:
                segments_dropped += 1
            continue
        if new_text != seg.text.strip():
            segments_modified += 1
        intermediate.append(TranscriptSegment(start=seg.start, end=seg.end, text=new_text))

    # 2) Limpieza de bucles idénticos repetidos >= 6 segmentos consecutivos
    idx = 0
    total = len(intermediate)
    while idx < total:
        norm = _normalize_segment_for_loop(intermediate[idx].text)
        if not norm:
            cleaned_list.append(intermediate[idx])
            idx += 1
            continue

        run_end = idx + 1
        while run_end < total and _normalize_segment_for_loop(intermediate[run_end].text) == norm:
            run_end += 1

        run_len = run_end - idx
        if run_len >= 6:
            cleaned_list.append(intermediate[idx])
            second = intermediate[idx + 1]
            cleaned_list.append(
                TranscriptSegment(
                    start=second.start,
                    end=second.end,
                    text=f"{second.text} [repetición ASR omitida]",
                )
            )
            phrase_loops_cleaned += 1
            segments_modified += 1
            segments_dropped += run_len - 2
        else:
            cleaned_list.extend(intermediate[idx:run_end])
        idx = run_end

    stats = AsrCleanupStats(
        segments_modified=segments_modified,
        segments_dropped=segments_dropped,
        char_runs_cleaned=char_runs_cleaned,
        phrase_loops_cleaned=phrase_loops_cleaned,
    )
    return cleaned_list, stats
