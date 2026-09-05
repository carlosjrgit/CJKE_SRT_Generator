"""
Testes do motor de segmentação por idioma (JA, ZH, KO, EN).
"""

import pytest
from subtitles.models import TranscriptionSegment, WordTiming
from subtitles.segmenter import SubtitleSegmenter


def test_segment_english():
    segmenter = SubtitleSegmenter(language_code="en")

    words = [
        WordTiming(word="Good", start=1.0, end=1.3),
        WordTiming(word="morning", start=1.3, end=1.8),
        WordTiming(word="everyone.", start=1.8, end=2.4),
        WordTiming(word="Today", start=2.8, end=3.1),
        WordTiming(word="we", start=3.1, end=3.3),
        WordTiming(word="will", start=3.3, end=3.5),
        WordTiming(word="discuss", start=3.5, end=3.9),
        WordTiming(word="the", start=3.9, end=4.1),
        WordTiming(word="plan.", start=4.1, end=4.5),
    ]
    seg = TranscriptionSegment(
        id=1,
        start=1.0,
        end=4.5,
        text="Good morning everyone. Today we will discuss the plan.",
        words=words
    )

    blocks = segmenter.segment([seg])
    assert len(blocks) >= 2
    assert "Good morning everyone." in blocks[0].text
    assert "Today we will discuss the plan." in blocks[1].text
    assert blocks[0].index == 1
    assert blocks[1].index == 2


def test_segment_japanese():
    segmenter = SubtitleSegmenter(language_code="ja")

    words = [
        WordTiming(word="こんにちは", start=1.0, end=1.5),
        WordTiming(word="。", start=1.5, end=1.6),
        WordTiming(word="今日の", start=2.0, end=2.4),
        WordTiming(word="天気は", start=2.4, end=2.8),
        WordTiming(word="とても", start=2.8, end=3.1),
        WordTiming(word="良いですね", start=3.1, end=3.7),
        WordTiming(word="。", start=3.7, end=3.8),
    ]
    seg = TranscriptionSegment(
        id=1,
        start=1.0,
        end=3.8,
        text="こんにちは。今日の天気はとても良いですね。",
        words=words
    )

    blocks = segmenter.segment([seg])
    assert len(blocks) >= 2
    # Sem espaços artificiais inseridos no Japonês
    assert "こんにちは。" in blocks[0].text
    assert "今日の天気はとても良いですね。" in blocks[1].text


def test_segment_chinese():
    segmenter = SubtitleSegmenter(language_code="zh")

    words = [
        WordTiming(word="你好", start=1.0, end=1.4),
        WordTiming(word="！", start=1.4, end=1.5),
        WordTiming(word="请问", start=1.8, end=2.2),
        WordTiming(word="你在做什么", start=2.2, end=3.0),
        WordTiming(word="？", start=3.0, end=3.1),
    ]
    seg = TranscriptionSegment(
        id=1,
        start=1.0,
        end=3.1,
        text="你好！请问你在做什么？",
        words=words
    )

    blocks = segmenter.segment([seg])
    assert len(blocks) >= 2
    assert "你好！" in blocks[0].text
    assert "请问你在做什么？" in blocks[1].text


def test_segment_korean():
    segmenter = SubtitleSegmenter(language_code="ko")

    words = [
        WordTiming(word="안녕하세요.", start=1.0, end=1.8),
        WordTiming(word="오늘", start=2.2, end=2.6),
        WordTiming(word="만나서", start=2.6, end=3.0),
        WordTiming(word="반갑습니다.", start=3.0, end=3.8),
    ]
    seg = TranscriptionSegment(
        id=1,
        start=1.0,
        end=3.8,
        text="안녕하세요. 오늘 만나서 반갑습니다.",
        words=words
    )

    blocks = segmenter.segment([seg])
    assert len(blocks) >= 2
    assert "안녕하세요." in blocks[0].text
    assert "오늘 만나서 반갑습니다." in blocks[1].text


def test_minimum_display_duration():
    segmenter = SubtitleSegmenter(language_code="en")

    # Segmento de apenas 100ms
    seg = TranscriptionSegment(
        id=1,
        start=10.0,
        end=10.1,
        text="Yes.",
        words=[WordTiming(word="Yes.", start=10.0, end=10.1)]
    )

    blocks = segmenter.segment([seg])
    assert len(blocks) == 1
    # Duração ajustada para pelo menos min_duration_sec (0.8s)
    assert blocks[0].duration >= 0.8
