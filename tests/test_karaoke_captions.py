import json
import os
import re

from core.karaoke_captions import (
    WordTiming,
    WordTimingExtractor,
    build_karaoke_events,
    build_karaoke_text,
    display_width,
    escape_ass_text,
    group_words_into_lines,
    load_cached_words,
    parse_whisper_words,
    save_cached_words,
    words_sidecar_path,
)


def _w(text, start, end):
    return WordTiming(text=text, start=start, end=end)


def test_parse_whisper_words_flattens_sorts_and_skips_blank_words():
    result = {
        "segments": [
            {"words": [{"word": " world", "start": 1.0, "end": 1.4}]},
            {
                "words": [
                    {"word": "Hello", "start": 0.2, "end": 0.6},
                    {"word": "  ", "start": 0.6, "end": 0.7},
                    {"word": " broken", "start": "bad", "end": 2.0},
                    {"word": " backwards", "start": 3.0, "end": 2.5},
                ]
            },
            {"text": "segment without words"},
        ]
    }

    words = parse_whisper_words(result)

    assert words == [
        _w("Hello", 0.2, 0.6),
        _w(" world", 1.0, 1.4),
        _w(" backwards", 3.0, 3.0),
    ]


def test_display_width_counts_cjk_as_double():
    assert display_width("abc") == 3
    assert display_width("你好a") == 5


def test_group_words_breaks_on_width_pause_and_sentence_end():
    words = [
        _w("One", 0.0, 0.3),
        _w(" two.", 0.3, 0.6),          # sentence end -> break after
        _w(" Three", 0.7, 1.0),
        _w(" four", 2.5, 2.8),          # 1.5s pause -> break before
        _w(" five", 2.8, 3.0),
        _w(" sixsixsix", 3.0, 3.3),     # would exceed 15 chars -> break before
    ]

    lines = group_words_into_lines(words, max_chars=15, max_line_seconds=10)

    assert [[w.text for w in line] for line in lines] == [
        ["One", " two."],
        [" Three"],
        [" four", " five"],
        [" sixsixsix"],
    ]


def test_group_words_breaks_on_max_line_duration():
    words = [_w(f" w{i}", i * 1.0, i * 1.0 + 0.5) for i in range(5)]

    lines = group_words_into_lines(words, max_chars=100, max_line_seconds=2.0, max_word_gap=5)

    assert [len(line) for line in lines] == [2, 2, 1]


def test_group_words_wraps_cjk_by_display_width():
    words = [_w(char, i * 0.2, i * 0.2 + 0.2) for i, char in enumerate("一二三四五六")]

    lines = group_words_into_lines(words, max_chars=8, max_line_seconds=10)

    assert ["".join(w.text for w in line) for line in lines] == ["一二三", "四五六"]


def test_group_words_balances_long_sentence_instead_of_orphaning_last_word():
    # Real Whisper output from the end-to-end check: greedy wrapping produced
    # "Today we are testing karaoke" + "captions." on its own line.
    words = [
        _w("Today", 2.34, 2.86),
        _w(" we", 2.86, 3.12),
        _w(" are", 3.12, 3.24),
        _w(" testing", 3.24, 3.68),
        _w(" karaoke", 3.68, 4.18),
        _w(" captions.", 4.18, 5.02),
    ]

    lines = group_words_into_lines(words, max_chars=32, max_line_seconds=3.5)

    assert ["".join(w.text for w in line).strip() for line in lines] == [
        "Today we are testing",
        "karaoke captions.",
    ]


def test_group_words_keeps_single_overlong_word_on_its_own_line():
    words = [_w("a", 0.0, 0.1), _w(" supercalifragilistic", 0.1, 0.5), _w(" b", 0.5, 0.6)]

    lines = group_words_into_lines(words, max_chars=10, max_line_seconds=10)

    assert [[w.text.strip() for w in line] for line in lines] == [
        ["a"],
        ["supercalifragilistic"],
        ["b"],
    ]


def test_build_karaoke_text_uses_absolute_grid_and_inserts_gaps():
    line = [
        _w(" Hello", 1.00, 1.40),
        _w(" big", 1.40, 1.56),
        _w(" world", 1.80, 2.30),
    ]

    text = build_karaoke_text(line)

    # First word loses its leading space; 0.24s silence before "world" -> {\k24}
    assert text == r"{\k40}Hello{\k16} big{\k24}{\k50} world"
    # Durations always add up to the last word's end time (no drift).
    total = sum(int(n) for n in re.findall(r"\\k(\d+)", text))
    assert total == 130


def test_build_karaoke_text_fill_effect_and_escaping():
    line = [_w("{bold}", 0.0, 0.5), _w(r" a\N", 0.5, 1.0)]

    text = build_karaoke_text(line, effect="fill")

    assert text == r"{\kf50}(bold){\kf50} a/N"
    assert escape_ass_text("x{y}\\z") == "x(y)/z"


def test_build_karaoke_text_handles_overlapping_words():
    line = [_w("a", 0.0, 0.5), _w(" b", 0.3, 0.4)]

    text = build_karaoke_text(line)

    # "b" starts before "a" ends: it is pushed to the cursor and gets min 1cs.
    assert text == r"{\k50}a{\k1} b"


def test_build_karaoke_events_never_overlap():
    words = [
        _w("First.", 0.0, 1.0),
        _w(" Second.", 1.1, 2.0),
        _w(" Third", 5.0, 5.5),
    ]

    events = build_karaoke_events(words, hold_seconds=0.3)

    assert [(e.start, e.end) for e in events] == [(0.0, 1.1), (1.1, 2.3), (5.0, 5.8)]
    for current, following in zip(events, events[1:]):
        assert current.end <= following.start


def test_build_karaoke_events_empty_input():
    assert build_karaoke_events([]) == []


def test_word_cache_round_trip_and_invalidation(tmp_path):
    clip = tmp_path / "rank_01_clip.mp4"
    clip.write_bytes(b"video-v1")
    words = [_w("Hi", 0.0, 0.5), _w(" 你好", 0.5, 1.0)]

    sidecar = save_cached_words(clip, words, model_name="base", language="en")

    assert sidecar == words_sidecar_path(clip) == tmp_path / "rank_01_clip.words.json"
    assert load_cached_words(clip) == words
    assert "你好" in sidecar.read_text(encoding="utf-8")

    # Re-rendered clip (different size) -> cache is stale.
    clip.write_bytes(b"video-v2-longer")
    assert load_cached_words(clip) is None


def test_load_cached_words_ignores_corrupt_or_old_version(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    sidecar = words_sidecar_path(clip)

    sidecar.write_text("{not json", encoding="utf-8")
    assert load_cached_words(clip) is None

    sidecar.write_text(json.dumps({"version": 0, "words": []}), encoding="utf-8")
    assert load_cached_words(clip) is None


def test_extractor_transcribes_once_then_uses_cache(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    calls = []

    def fake_transcribe(path, language):
        calls.append((path, language))
        return {
            "language": "en",
            "segments": [{"words": [{"word": " Hey", "start": 0.0, "end": 0.4}]}],
        }

    extractor = WordTimingExtractor(model_name="tiny", transcribe_fn=fake_transcribe)

    first = extractor.get_words(clip, language=None)
    second = extractor.get_words(clip, language=None)

    assert first == second == [_w(" Hey", 0.0, 0.4)]
    assert calls == [(clip, None)]
    cached = json.loads(words_sidecar_path(clip).read_text(encoding="utf-8"))
    assert cached["model"] == "tiny"
    assert cached["language"] == "en"


def test_extractor_does_not_cache_empty_results(tmp_path):
    clip = tmp_path / "silent.mp4"
    clip.write_bytes(b"x")

    extractor = WordTimingExtractor(transcribe_fn=lambda path, language: {"segments": []})

    assert extractor.get_words(clip) == []
    assert not os.path.exists(words_sidecar_path(clip))
