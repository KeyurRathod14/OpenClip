from pathlib import Path

import pytest

from core.karaoke_captions import WordTimingExtractor
from core.subtitle_burner import (
    KARAOKE_HIGHLIGHT_COLORS,
    SubtitleBurner,
    SubtitlePreparationJob,
    SubtitleStyleConfig,
)

SRT = (
    "1\n"
    "00:00:00,000 --> 00:00:02,000\n"
    "Hello big world\n"
)


@pytest.fixture(autouse=True)
def _fixed_font(monkeypatch):
    monkeypatch.setattr(
        SubtitleBurner,
        "_resolve_ass_font",
        classmethod(lambda cls, language: ("Test Font", None)),
    )


def _fake_extractor(words=None, error=None, calls=None):
    words = words if words is not None else [
        {"word": " Hello", "start": 0.0, "end": 0.4},
        {"word": " big", "start": 0.4, "end": 0.6},
        {"word": " world.", "start": 0.9, "end": 1.3},
    ]

    def transcribe(path, language):
        if calls is not None:
            calls.append((Path(path).name, language))
        if error:
            raise error
        return {"segments": [{"words": words}]}

    return WordTimingExtractor(model_name="fake", transcribe_fn=transcribe)


def _clip(tmp_path, srt_text=SRT):
    mp4 = tmp_path / "rank_01_clip.mp4"
    mp4.write_bytes(b"fake video")
    srt = tmp_path / "rank_01_clip.srt"
    srt.write_text(srt_text, encoding="utf-8")
    return mp4, srt


def _karaoke_burner(extractor, **style):
    return SubtitleBurner(
        subtitle_style_config=SubtitleStyleConfig(caption_mode="karaoke", **style),
        word_timing_extractor=extractor,
    )


def test_style_config_defaults_to_line_mode_and_normalizes_unknown_values():
    assert SubtitleStyleConfig().is_karaoke is False

    config = SubtitleStyleConfig(
        caption_mode="bogus", karaoke_highlight_color="plaid", karaoke_effect="spin"
    ).normalized()

    assert (config.caption_mode, config.karaoke_highlight_color, config.karaoke_effect) == (
        "line",
        "yellow",
        "word",
    )


def test_style_config_round_trip_and_old_payloads():
    config = SubtitleStyleConfig(
        caption_mode="karaoke", karaoke_highlight_color="cyan", karaoke_effect="fill"
    )

    assert SubtitleStyleConfig.from_dict(config.to_dict()) == config
    # Payloads saved before karaoke existed keep line mode.
    legacy = SubtitleStyleConfig.from_dict({"preset": "clean", "font_size": "large"})
    assert legacy.caption_mode == "line"
    assert legacy.preset == "clean"


def test_prepare_ass_for_clip_writes_karaoke_captions(tmp_path):
    mp4, srt = _clip(tmp_path)
    ass = tmp_path / "out.ass"
    burner = _karaoke_burner(_fake_extractor(), karaoke_highlight_color="green")

    assert burner.prepare_ass_for_clip(srt, ass, video_path=mp4) is True

    content = ass.read_text(encoding="utf-8")
    # Primary = highlight colour, Secondary = preset's normal (white) text colour.
    assert f"Style: Karaoke,Test Font,80,{KARAOKE_HIGHLIGHT_COLORS['green']},&H00FFFFFF," in content
    assert "Style: Original" not in content
    assert (
        r"Dialogue: 0,0:00:00.00,0:00:01.60,Karaoke,,0,0,0,,"
        r"{\k40}Hello{\k20} big{\k30}{\k40} world."
    ) in content
    # Word timings are cached next to the clip.
    assert (tmp_path / "rank_01_clip.words.json").exists()


def test_fill_effect_and_boxed_background(tmp_path):
    mp4, srt = _clip(tmp_path)
    ass = tmp_path / "out.ass"
    burner = _karaoke_burner(_fake_extractor(), karaoke_effect="fill", background_style="solid_box")

    burner.prepare_ass_for_clip(srt, ass, video_path=mp4)

    content = ass.read_text(encoding="utf-8")
    assert r",Karaoke,,0,0,0,,\h{\kf40}Hello" in content
    assert content.rstrip().endswith(r"world.\h")


def test_karaoke_skips_translation(tmp_path):
    mp4, srt = _clip(tmp_path)
    ass = tmp_path / "out.ass"
    burner = _karaoke_burner(_fake_extractor())

    class ExplodingClient:
        def simple_chat(self, *args, **kwargs):
            raise AssertionError("translation must not run in karaoke mode")

    burner.client = ExplodingClient()
    translated_out = tmp_path / "rank_01_clip.translated.srt"

    assert burner.prepare_ass_for_clip(
        srt, ass, "Simplified Chinese", translated_output_path=translated_out, video_path=mp4
    )
    assert "Karaoke" in ass.read_text(encoding="utf-8")
    assert not translated_out.exists()


@pytest.mark.parametrize(
    "extractor_kwargs, video_path_given",
    [
        ({}, False),                                   # no clip video passed (e.g. editor)
        ({"error": RuntimeError("whisper crashed")}, True),
        ({"words": []}, True),                         # silent clip
    ],
)
def test_karaoke_falls_back_to_line_subtitles(tmp_path, extractor_kwargs, video_path_given):
    mp4, srt = _clip(tmp_path)
    ass = tmp_path / "out.ass"
    burner = _karaoke_burner(_fake_extractor(**extractor_kwargs))

    ok = burner.prepare_ass_for_clip(srt, ass, video_path=mp4 if video_path_given else None)

    content = ass.read_text(encoding="utf-8")
    assert ok is True
    assert "Style: Original" in content
    assert ",Original,,0,0,0,,Hello big world" in content
    assert "Karaoke" not in content


def test_prepare_ass_for_clips_passes_clip_video_to_karaoke(tmp_path):
    mp4, srt = _clip(tmp_path)
    calls = []
    burner = _karaoke_burner(_fake_extractor(calls=calls))
    job = SubtitlePreparationJob(mp4=mp4, srt=srt, ass_path=tmp_path / "ass" / "clip.ass")

    [result] = burner.prepare_ass_for_clips([job])

    assert result.ok
    assert calls == [("rank_01_clip.mp4", None)]
    assert "Karaoke" in job.ass_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello world", None),
        ("你好世界", "zh"),
        ("こんにちは世界", None),  # Japanese kanji + kana: let Whisper detect
    ],
)
def test_karaoke_language_hint(text, expected):
    assert SubtitleBurner._karaoke_language_hint([{"text": text}]) == expected


def test_seconds_to_ass_time():
    assert SubtitleBurner._seconds_to_ass_time(0) == "0:00:00.00"
    assert SubtitleBurner._seconds_to_ass_time(61.236) == "0:01:01.24"
    assert SubtitleBurner._seconds_to_ass_time(3725.5) == "1:02:05.50"


def test_preview_words_split_latin_and_cjk():
    latin = SubtitleBurner._preview_words("Hi there")
    cjk = SubtitleBurner._preview_words("你好")

    assert [(w.text, w.start) for w in latin] == [("Hi", 0.0), (" there", 0.2)]
    assert [w.text for w in cjk] == ["你", "好"]


def test_line_mode_never_creates_word_extractor(tmp_path):
    mp4, srt = _clip(tmp_path)
    burner = SubtitleBurner()

    burner.prepare_ass_for_clip(srt, tmp_path / "out.ass", video_path=mp4)

    assert burner._word_timing_extractor is None
    assert not (tmp_path / "rank_01_clip.words.json").exists()
