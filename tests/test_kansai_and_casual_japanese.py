"""
Testes abrangentes de preservação de japonês casual, Kansai-ben e diálogos com sujeito elíptico.
Garante que a pipeline nunca degrade construções coloquiais autênticas.
"""

import pytest
from subtitles.models import TranscriptionSegment
from japanese.validator import JapaneseTranscriptValidator
from subtitles.segmenter import SubtitleSegmenter


def test_casual_dialogue_pipeline():
    """Valida um diálogo coloquial em japonês com gírias e elipses."""
    dialogue = [
        "ねえ、昨日言ってた映画、もう見た？",
        "いや、まだ見てないよ。面白い？",
        "めっちゃ面白かった！絶対に見たほうがいいって！",
        "マジで？じゃあ今週末行ってみるわ。",
    ]

    segmenter = SubtitleSegmenter(language_code="ja")
    segments = [
        TranscriptionSegment(id=i, start=float(i*3), end=float(i*3+2.5), text=line)
        for i, line in enumerate(dialogue)
    ]

    # Validar que nenhuma linha válida é corrompida
    for seg in segments:
        validated = JapaneseTranscriptValidator.validate_segment(seg)
        assert validated.text in dialogue

    blocks = segmenter.segment(segments)
    assert len(blocks) == 4
    assert "めっちゃ面白かった！" in blocks[2].text


def test_kansai_ben_dialogue_pipeline():
    """Valida diálogo em Kansai-ben autêntico."""
    kansai_dialogue = [
        "何してんの？",
        "別に何もしらんわ。",
        "そんなん言うたらあかんやん！",
        "せやかて工藤、ほんまのことやし。",
    ]

    segmenter = SubtitleSegmenter(language_code="ja")
    segments = [
        TranscriptionSegment(id=i, start=float(i*2.5), end=float(i*2.5+2), text=line)
        for i, line in enumerate(kansai_dialogue)
    ]

    blocks = segmenter.segment(segments)
    assert len(blocks) == 4
    for b in blocks:
        assert len(b.text) > 0
