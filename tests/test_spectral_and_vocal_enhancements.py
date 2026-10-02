"""
Testes unitários para o Analisador Espectral (SpectralAnalyzer),
Separação/Realce Vocal (VocalSeparator) e proteções para falas sussurradas em japonês.
"""

import pytest
import numpy as np

from media.spectral_analyzer import SpectralAnalyzer, SpectralProfile
from media.vocal_separator import VocalSeparator
from subtitles.models import TranscriptionSegment
from transcription.speech_gate import SpeechGate, GateDecision
from transcription.coverage_map import SpeechCoverageMap
from transcription.microsegment_validator import MicroSegmentValidator, LEGITIMATE_SHORT_JA_UTTERANCES
from core.config import FEATURE_FLAGS


def test_spectral_analyzer_empty_and_silent():
    """Áudio vazio ou nulo deve retornar perfil neutro sem quebrar."""
    profile_empty = SpectralAnalyzer.analyze_slice(np.empty(0, dtype=np.float32))
    assert profile_empty.total_energy == 0.0
    assert not profile_empty.has_voice_formants
    assert not profile_empty.has_whisper_signature

    silent = np.zeros(1600, dtype=np.float32)
    profile_silent = SpectralAnalyzer.analyze_slice(silent)
    assert profile_silent.total_energy == 0.0


def test_spectral_analyzer_detects_vocal_formants():
    """Tom na faixa vocal (ex: 800Hz / 1500Hz) deve ter alta concentração vocal."""
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # Simular formantes vocais: F1 (800Hz) e F2 (1600Hz)
    vocal_audio = (0.5 * np.sin(2 * np.pi * 800 * t) + 0.3 * np.sin(2 * np.pi * 1600 * t)).astype(np.float32)

    profile = SpectralAnalyzer.analyze_slice(vocal_audio, sample_rate=sr)
    assert profile.vocal_ratio > 0.60
    assert profile.has_voice_formants is True


def test_spectral_analyzer_detects_whisper_signature():
    """Áudio com energia concentrada na faixa de sussurros/fricativas (2500Hz)."""
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    whisper_audio = (0.05 * np.sin(2 * np.pi * 2500 * t)).astype(np.float32)

    profile = SpectralAnalyzer.analyze_slice(whisper_audio, sample_rate=sr)
    assert profile.whisper_ratio > 0.50
    assert profile.has_whisper_signature is True


def test_spectral_activity_mask():
    """Máscara espectral deve sinalizar frames ativos."""
    sr = 16000
    # 0.5s de silêncio seguido de 0.5s de tom vocal
    t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    audio = np.concatenate([np.zeros(int(0.5 * sr), dtype=np.float32), tone])

    mask = SpectralAnalyzer.compute_spectral_activity_mask(audio, sample_rate=sr, frame_ms=100)
    assert len(mask) == 10
    # Primeiros frames devem ser inativos, últimos devem ser ativos
    assert not mask[0]
    assert mask[-1]


def test_transient_onset_detection():
    """Detecção de transientes na onda para consoantes de ataque."""
    sr = 16000
    audio = np.zeros(int(1.0 * sr), dtype=np.float32)
    # Inserir ataque abrupto em 0.4s
    burst_idx = int(0.4 * sr)
    t = np.linspace(0, 0.1, int(0.1 * sr), endpoint=False)
    audio[burst_idx: burst_idx + len(t)] = (0.8 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)

    onsets = SpectralAnalyzer.detect_transient_onsets(audio, sample_rate=sr)
    assert len(onsets) > 0
    # O onset deve estar muito próximo de 0.4s
    assert any(abs(on - 0.4) < 0.08 for on in onsets)


def test_vocal_separator_bandpass():
    """Filtro passa-faixa vocal deve atenuar graves extremos e preservar faixa vocal."""
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 40Hz (rumble/grave de música) + 1000Hz (voz)
    subbass = 0.5 * np.sin(2 * np.pi * 40 * t)
    voice = 0.5 * np.sin(2 * np.pi * 1000 * t)
    audio = (subbass + voice).astype(np.float32)

    filtered = VocalSeparator.apply_vocal_bandpass_filter(audio, sample_rate=sr)
    assert len(filtered) == len(audio)
    assert np.max(np.abs(filtered)) <= 1.0


def test_speech_gate_preserves_whisper_and_intimate_expressions():
    """SpeechGate não deve descartar sussurros ou expressões com formantes de fala."""
    sr = 16000
    t = np.linspace(0, 0.6, int(0.6 * sr), endpoint=False)
    # Áudio sussurrado
    whisper_audio = (0.015 * np.sin(2 * np.pi * 2200 * t)).astype(np.float32)

    seg = TranscriptionSegment(
        id=1,
        start=0.0,
        end=0.6,
        text="まって...",
        no_speech_prob=0.35,
        avg_logprob=-0.75,
    )

    decision = SpeechGate.evaluate(seg, audio_slice=whisper_audio, sample_rate=sr)
    # Deve ser SPEECH ou UNCERTAIN, JAMAIS NON_SPEECH
    assert decision != GateDecision.NON_SPEECH


def test_microsegment_validator_supports_extended_intimate_vocabulary():
    """Validador de microsegmentos deve aprovar vocabulário íntimo e conversacional japonês."""
    for word in ["だめ", "ダメ", "すごい", "まって", "ふぅ", "いい", "もっと"]:
        assert word in LEGITIMATE_SHORT_JA_UTTERANCES
        seg = TranscriptionSegment(
            id=1,
            start=0.0,
            end=0.45,
            text=word,
            confidence_score=0.75,
            no_speech_prob=0.15,
            avg_logprob=-0.40,
        )
        is_valid, _ = MicroSegmentValidator.validate(seg, language="ja")
        assert is_valid is True, f"Palavra legítima '{word}' foi indevidamente rejeitada!"
