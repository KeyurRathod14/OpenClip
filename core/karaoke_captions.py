#!/usr/bin/env python3
"""
Karaoke (word-by-word) captions.

Turns word-level timestamps into ASS karaoke dialogue lines, where each word
is highlighted as it is spoken (TikTok / Reels style).

Word timings come from re-transcribing each *finished clip* with Whisper's
``word_timestamps=True``. Working on the clip rather than the full source has
two benefits:

* it works no matter where the original transcript came from (platform
  subtitles, Paraformer, Whisper), since none of those keep word timings;
* clip-relative timestamps need no offset or speed correction.

Results are cached next to the clip as ``<clip>.words.json`` and invalidated
when the clip file changes (size or modification time).
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from core.config import (
    KARAOKE_MAX_CHARS_PER_LINE,
    KARAOKE_MAX_LINE_SECONDS,
    KARAOKE_WHISPER_MODEL,
)

logger = logging.getLogger(__name__)

WORDS_SIDECAR_SUFFIX = ".words.json"
WORDS_CACHE_VERSION = 1

KARAOKE_EFFECT_TAGS = {
    "word": r"\k",   # each word switches to the highlight colour when it starts
    "fill": r"\kf",  # each word fills left-to-right while it is spoken
}

# Gap (seconds) between two words that forces a new caption line.
KARAOKE_MAX_WORD_GAP_SECONDS = 0.8
# How long a line stays on screen after its last word, unless the next line starts sooner.
KARAOKE_LINE_HOLD_SECONDS = 0.3

_SENTENCE_END_RE = re.compile(r"[.!?。！？…]$")
_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯]")


@dataclass(frozen=True)
class WordTiming:
    """A single spoken word with clip-relative start/end times in seconds."""

    text: str
    start: float
    end: float

    def to_dict(self) -> dict:
        return {"text": self.text, "start": round(self.start, 3), "end": round(self.end, 3)}

    @classmethod
    def from_dict(cls, payload: dict) -> "WordTiming":
        return cls(text=str(payload["text"]), start=float(payload["start"]), end=float(payload["end"]))


@dataclass(frozen=True)
class KaraokeEvent:
    """One on-screen caption line with inline karaoke timing tags."""

    start: float
    end: float
    text: str


# ----------------------------------------------------------------------
# Word extraction
# ----------------------------------------------------------------------


def words_sidecar_path(video_path: str | Path) -> Path:
    return Path(video_path).with_suffix(WORDS_SIDECAR_SUFFIX)


def _video_fingerprint(video_path: Path) -> dict:
    stat = video_path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_cached_words(video_path: str | Path) -> list[WordTiming] | None:
    """Return cached words for ``video_path`` if the cache matches the current file."""
    video_path = Path(video_path)
    sidecar = words_sidecar_path(video_path)
    if not sidecar.exists() or not video_path.exists():
        return None
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        if payload.get("version") != WORDS_CACHE_VERSION:
            return None
        if payload.get("video") != _video_fingerprint(video_path):
            return None
        return [WordTiming.from_dict(item) for item in payload.get("words", [])]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(f"Ignoring unreadable word timing cache {sidecar.name}: {exc}")
        return None


def save_cached_words(
    video_path: str | Path,
    words: list[WordTiming],
    model_name: str,
    language: str | None,
) -> Path:
    video_path = Path(video_path)
    sidecar = words_sidecar_path(video_path)
    payload = {
        "version": WORDS_CACHE_VERSION,
        "video": _video_fingerprint(video_path),
        "model": model_name,
        "language": language,
        "words": [word.to_dict() for word in words],
    }
    sidecar.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return sidecar


def parse_whisper_words(result: dict) -> list[WordTiming]:
    """Flatten ``whisper.transcribe(..., word_timestamps=True)`` output into words."""
    words: list[WordTiming] = []
    for segment in result.get("segments") or []:
        for item in segment.get("words") or []:
            text = str(item.get("word", ""))
            if not text.strip():
                continue
            try:
                start = float(item["start"])
                end = float(item["end"])
            except (KeyError, TypeError, ValueError):
                continue
            start = max(0.0, start)
            end = max(start, end)
            words.append(WordTiming(text=text, start=start, end=end))
    words.sort(key=lambda word: (word.start, word.end))
    return words


TranscribeFn = Callable[[Path, str | None], dict]


class WordTimingExtractor:
    """Extract (and cache) word-level timestamps for a clip using Whisper.

    The Whisper model is loaded lazily and shared across calls. Transcription
    is serialized with a lock because callers may prepare subtitles for
    several clips from a thread pool.
    """

    _model_lock = threading.Lock()

    def __init__(
        self,
        model_name: str = KARAOKE_WHISPER_MODEL,
        transcribe_fn: TranscribeFn | None = None,
    ):
        self.model_name = model_name
        self._transcribe_fn = transcribe_fn
        self._model = None

    def get_words(self, video_path: str | Path, language: str | None = None) -> list[WordTiming]:
        video_path = Path(video_path)
        cached = load_cached_words(video_path)
        if cached is not None:
            logger.info(f"  Using cached word timings: {words_sidecar_path(video_path).name}")
            return cached

        logger.info(
            f"  Extracting word timings for {video_path.name} "
            f"(whisper model: {self.model_name}, language: {language or 'auto'})"
        )
        with self._model_lock:
            result = (self._transcribe_fn or self._whisper_transcribe)(video_path, language)
        words = parse_whisper_words(result)
        detected_language = language or result.get("language")
        if words:
            save_cached_words(video_path, words, self.model_name, detected_language)
        return words

    def _whisper_transcribe(self, video_path: Path, language: str | None) -> dict:
        import whisper

        from core.transcript_generation_whisper import build_whisper_initial_prompt

        if self._model is None:
            self._model = whisper.load_model(self.model_name)
        return self._model.transcribe(
            str(video_path),
            language=language,
            word_timestamps=True,
            initial_prompt=build_whisper_initial_prompt(language),
            fp16=self._model.device.type == "cuda",
            verbose=None,
        )


# ----------------------------------------------------------------------
# Line grouping and ASS karaoke text
# ----------------------------------------------------------------------


def display_width(text: str) -> int:
    """Approximate rendered width: CJK characters count double."""
    return sum(2 if _CJK_RE.match(char) else 1 for char in text)


def _join_words(words: Iterable[WordTiming]) -> str:
    # Whisper keeps each word's leading space (English) or none (CJK), so
    # plain concatenation reproduces the natural spacing for both.
    return "".join(word.text for word in words).strip()


def _split_into_phrases(words: list[WordTiming], max_word_gap: float) -> list[list[WordTiming]]:
    """Split at sentence ends and at pauses longer than ``max_word_gap``."""
    phrases: list[list[WordTiming]] = []
    current: list[WordTiming] = []
    for word in words:
        if current:
            previous = current[-1]
            long_pause = word.start - previous.end > max_word_gap
            sentence_end = bool(_SENTENCE_END_RE.search(previous.text.strip()))
            if long_pause or sentence_end:
                phrases.append(current)
                current = []
        current.append(word)
    if current:
        phrases.append(current)
    return phrases


def _split_balanced(words: list[WordTiming], parts: int) -> list[list[WordTiming]]:
    """Split words into ``parts`` lines of roughly equal display width."""
    target = display_width(_join_words(words)) / parts
    lines: list[list[WordTiming]] = []
    current: list[WordTiming] = []
    for index, word in enumerate(words):
        if current and len(lines) < parts - 1:
            remaining_words = len(words) - index
            remaining_parts_after_cut = parts - len(lines) - 1
            current_width = display_width(_join_words(current))
            extended_width = display_width(_join_words([*current, word]))
            closer_without_word = abs(extended_width - target) > abs(current_width - target)
            must_cut = remaining_words <= remaining_parts_after_cut
            if closer_without_word or must_cut:
                lines.append(current)
                current = []
        current.append(word)
    lines.append(current)
    return lines


def group_words_into_lines(
    words: list[WordTiming],
    max_chars: int = KARAOKE_MAX_CHARS_PER_LINE,
    max_line_seconds: float = KARAOKE_MAX_LINE_SECONDS,
    max_word_gap: float = KARAOKE_MAX_WORD_GAP_SECONDS,
) -> list[list[WordTiming]]:
    """Split words into short, balanced caption lines.

    Words are first split into phrases at sentence ends and pauses longer
    than ``max_word_gap``. A phrase that is wider than ``max_chars`` (display
    width) or longer than ``max_line_seconds`` is then divided into the
    fewest lines of roughly equal width that all fit, so a long sentence
    becomes "Today we are testing / karaoke captions." rather than leaving a
    single orphaned word on the last line.
    """

    def fits(line: list[WordTiming]) -> bool:
        if len(line) == 1:
            return True  # a single word can't be split further
        return (
            display_width(_join_words(line)) <= max_chars
            and line[-1].end - line[0].start <= max_line_seconds
        )

    lines: list[list[WordTiming]] = []
    for phrase in _split_into_phrases(words, max_word_gap):
        width = display_width(_join_words(phrase))
        duration = phrase[-1].end - phrase[0].start
        min_parts = max(1, math.ceil(width / max_chars), math.ceil(duration / max_line_seconds))
        for parts in range(min(min_parts, len(phrase)), len(phrase) + 1):
            candidate = _split_balanced(phrase, parts)
            if all(fits(line) for line in candidate):
                lines.extend(candidate)
                break
    return lines


def escape_ass_text(text: str) -> str:
    """Neutralize characters that ASS would treat as override tags."""
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def _centiseconds(seconds: float) -> int:
    return int(round(seconds * 100))


def build_karaoke_text(line: list[WordTiming], effect: str = "word") -> str:
    """Build the ASS text for one line, e.g. ``{\\k40}Hello{\\k12}{\\k35} world``.

    Durations are computed on an absolute centisecond grid relative to the
    line start, so rounding errors never accumulate across a line. Silences
    between words become empty karaoke syllables to keep later words in sync.
    """
    if not line:
        return ""
    tag = KARAOKE_EFFECT_TAGS.get(effect, KARAOKE_EFFECT_TAGS["word"])
    line_start = line[0].start
    cursor_cs = 0
    parts: list[str] = []
    for index, word in enumerate(line):
        start_cs = max(cursor_cs, _centiseconds(word.start - line_start))
        end_cs = max(start_cs + 1, _centiseconds(word.end - line_start))
        if start_cs > cursor_cs:
            parts.append(f"{{{tag}{start_cs - cursor_cs}}}")
        text = word.text.lstrip() if index == 0 else word.text
        parts.append(f"{{{tag}{end_cs - start_cs}}}{escape_ass_text(text)}")
        cursor_cs = end_cs
    return "".join(parts)


def build_karaoke_events(
    words: list[WordTiming],
    effect: str = "word",
    max_chars: int = KARAOKE_MAX_CHARS_PER_LINE,
    max_line_seconds: float = KARAOKE_MAX_LINE_SECONDS,
    hold_seconds: float = KARAOKE_LINE_HOLD_SECONDS,
) -> list[KaraokeEvent]:
    """Convert words into timed caption lines that never overlap."""
    lines = group_words_into_lines(words, max_chars=max_chars, max_line_seconds=max_line_seconds)
    events: list[KaraokeEvent] = []
    for index, line in enumerate(lines):
        start = line[0].start
        end = max(word.end for word in line) + hold_seconds
        if index + 1 < len(lines):
            end = min(end, lines[index + 1][0].start)
        end = max(end, start + 0.01)
        events.append(KaraokeEvent(start=start, end=end, text=build_karaoke_text(line, effect)))
    return events
