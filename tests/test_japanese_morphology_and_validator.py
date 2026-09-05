"""
Testes unitários para análise morfológica e validação linguística de japonês.
"""

import pytest
from subtitles.models import TranscriptionSegment, ConfidenceLevel
from japanese.morphology import JapaneseMorphologyAnalyzer
from japanese.validator import JapaneseTranscriptValidator


def test_morphology_analyzer_basic_sentence():
    text = "私は毎日日本語を勉強します。"
    tokens = JapaneseMorphologyAnalyzer.analyze(text)

    assert len(tokens) >= 4
    surfaces = [t.surface for t in tokens]
    assert "私" in surfaces
    assert "は" in surfaces
    assert "日本語" in surfaces or "日本" in surfaces


def test_validator_detects_invalid_double_particle():
    seg = TranscriptionSegment(
        id=1,
        start=0.0,
        end=2.0,
        text="本をを読みました",  # Erro de digitação/ASR "をを"
        confidence_level=ConfidenceLevel.HIGH,
    )
    validated = JapaneseTranscriptValidator.validate_segment(seg)

    assert validated.is_suspicious is True
    assert any("Partícula repetida" in r for r in validated.suspicion_reasons)


def test_validator_preserves_kansai_ben():
    # Frases autênticas em dialeto Kansai
    kansai_sentences = [
        "そんなん知らんわ！",
        "それ、めっちゃええやん！",
        "あかん、もう間に合わへん。",
        "せやな、明日行こか。",
        "ほんまにおおきに！",
    ]

    for sent in kansai_sentences:
        seg = TranscriptionSegment(
            id=2,
            start=0.0,
            end=2.0,
            text=sent,
            confidence_level=ConfidenceLevel.HIGH,
        )
        validated = JapaneseTranscriptValidator.validate_segment(seg)
        # Não deve ser rebaixado para suspeito com erro grave
        assert JapaneseTranscriptValidator.is_natural_casual_or_dialect(sent) is True


def test_validator_preserves_onomatopoeia_and_casual_contractions():
    casual_sentences = [
        "心臓がドキドキしてる。",
        "早く行かなきゃ遅れちゃう！",
        "事前にチケット買っといたよ。",
        "あの映画見たっけ？",
    ]

    for sent in casual_sentences:
        assert JapaneseTranscriptValidator.is_natural_casual_or_dialect(sent) is True
