"""
Testes unitários para o analisador de confiança acústica e detector de alucinações.
"""

import pytest
from subtitles.models import TranscriptionSegment, WordTiming, ConfidenceLevel
from transcription.confidence import ConfidenceAnalyzer
from transcription.hallucination_detector import HallucinationDetector


def test_confidence_analyzer_high_confidence():
    words = [
        WordTiming(word="こんにちは", start=0.0, end=0.8, probability=0.98),
        WordTiming(word="世界", start=0.8, end=1.4, probability=0.95),
    ]
    seg = TranscriptionSegment(
        id=1,
        start=0.0,
        end=1.4,
        text="こんにちは世界",
        words=words,
        avg_logprob=-0.15,
        no_speech_prob=0.01,
        compression_ratio=1.0,
    )
    evaluated = ConfidenceAnalyzer.evaluate_segment(seg, language="ja")

    assert evaluated.confidence_level == ConfidenceLevel.HIGH
    assert evaluated.confidence_score >= 0.85
    assert evaluated.is_suspicious is False
    assert len(evaluated.suspicion_reasons) == 0


def test_confidence_analyzer_low_confidence():
    words = [
        WordTiming(word="???", start=0.0, end=0.5, probability=0.20),
        WordTiming(word="abc", start=0.5, end=1.0, probability=0.15),
    ]
    seg = TranscriptionSegment(
        id=2,
        start=0.0,
        end=1.0,
        text="??? abc",
        words=words,
        avg_logprob=-1.30,
        no_speech_prob=0.60,
        compression_ratio=2.8,
    )
    evaluated = ConfidenceAnalyzer.evaluate_segment(seg, language="ja")

    assert evaluated.confidence_level in (ConfidenceLevel.LOW, ConfidenceLevel.VERY_LOW)
    assert evaluated.confidence_score < 0.50
    assert evaluated.is_suspicious is True
    assert len(evaluated.suspicion_reasons) > 0


def test_hallucination_detector_standard_youtube_outro():
    seg = TranscriptionSegment(
        id=3,
        start=10.0,
        end=12.0,
        text="ご視聴ありがとうございました",
        avg_logprob=-0.50,
        no_speech_prob=0.40,
    )
    assert HallucinationDetector.is_hallucination(seg, language="ja") is True


def test_hallucination_detector_sound_tags():
    seg = TranscriptionSegment(
        id=4,
        start=5.0,
        end=7.0,
        text="[音楽]",
    )
    assert HallucinationDetector.is_hallucination(seg, language="ja") is True


def test_hallucination_detector_cyclic_stutter():
    seg = TranscriptionSegment(
        id=5,
        start=20.0,
        end=25.0,
        text="ああああああああああああああ",
    )
    assert HallucinationDetector.is_hallucination(seg, language="ja") is True


def test_hallucination_detector_valid_speech():
    seg = TranscriptionSegment(
        id=6,
        start=30.0,
        end=33.0,
        text="明日の会議は何時から始まりますか？",
        avg_logprob=-0.12,
        no_speech_prob=0.01,
    )
    assert HallucinationDetector.is_hallucination(seg, language="ja") is False
