"""
Suíte abrangente de testes para validação das adaptações ao Perfil Acústico e Linguístico JAV:
1. Dinâmica extrema (sussurros <-> gritos) e soft limiter dinâmico;
2. Distinção entre vocalizações/respirações puras vs. fusão com fala articulada;
3. Repetições enfáticas rápidas, contrações fonéticas e alongamento expressivo de vogais;
4. Vocabulário explícito/coloquial, ambiguidade pragmática e detecção de homófonos ASR;
5. Sobreposição vocal simultânea de dois participantes;
6. Zumbidos mecânicos (vibradores/motores), respiração turbulenta e anúncios formais distantes;
7. Pesos de confiança calibrados e integração na UI (MainWindow).
"""

import pytest
import numpy as np
from PySide6.QtWidgets import QApplication

from core.config import FEATURE_FLAGS
from japanese.jav_profile import (
    JAV_INITIAL_PROMPT,
    JAV_HOTWORDS,
    is_pure_non_lexical_vocalization,
    contains_real_lexical_content,
    is_legitimate_emphatic_repetition,
    is_distant_background_announcement,
    detect_jav_homophone_anomalies,
)
from japanese.validator import JapaneseTranscriptValidator
from media.acoustic_profile import AcousticProfileAnalyzer
from media.spectral_analyzer import SpectralAnalyzer
from media.vocal_separator import VocalSeparator
from subtitles.models import TranscriptionSegment, WordTiming
from subtitles.overlap_resolver import OverlapResolver
from transcription.confidence import ConfidenceAnalyzer
from transcription.coverage_map import SpeechCoverageMap
from transcription.hallucination_detector import HallucinationDetector
from transcription.microsegment_validator import MicroSegmentValidator
from transcription.repetition_detector import RepetitionDetector
from transcription.speech_gate import SpeechGate, GateDecision
from ui.main_window import MainWindow


# ==============================================================================
# 1. DINÂMICA EXTREMA (SUSSURRO <-> GRITO) E SOFT LIMITER
# ==============================================================================
def test_soft_limiter_protects_whispers_from_scream_peaks():
    """Um pico súbito de grito no chunk não deve rebaixar o ganho de sussurros em outro trecho."""
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    whisper = (0.04 * np.sin(2 * np.pi * 1200 * t)).astype(np.float32)
    scream = (1.80 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    chunk = np.concatenate([whisper, scream])

    limited = VocalSeparator.apply_soft_limiter(chunk, threshold=0.85, ceiling=0.98)

    # Sem clipping acima de 1.0
    assert float(np.max(np.abs(limited))) <= 1.0
    # Trecho do sussurro deve permanecer 100% intacto (não reduzido pelo pico do grito!)
    whisper_rms_before = float(np.sqrt(np.mean(whisper ** 2)))
    whisper_rms_after = float(np.sqrt(np.mean(limited[: len(whisper)] ** 2)))
    assert abs(whisper_rms_after - whisper_rms_before) < 1e-5


def test_acoustic_profile_detects_wide_dynamic_range_and_hum():
    """AcousticProfileAnalyzer deve identificar ampla faixa dinâmica e zumbido mecânico persistente."""
    sr = 16000
    # 2s de áudio: 1.5s sussurro baixinho + 0.5s grito forte
    t_low = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    t_high = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)
    wide_audio = np.concatenate([
        (0.005 * np.sin(2 * np.pi * 800 * t_low)).astype(np.float32),
        (0.45 * np.sin(2 * np.pi * 1100 * t_high)).astype(np.float32),
    ])
    profile = AcousticProfileAnalyzer.analyze_audio_array(wide_audio, sample_rate=sr)
    assert profile.is_wide_dynamic_range is True
    assert profile.p95_rms > profile.noise_floor_rms * 10

    # Áudio dominado por zumbido mecânico constante de 150Hz (vibrador/motor)
    t_hum = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    hum_audio = (0.15 * np.sin(2 * np.pi * 150 * t_hum)).astype(np.float32)
    hum_profile = AcousticProfileAnalyzer.analyze_audio_array(hum_audio, sample_rate=sr)
    assert hum_profile.has_persistent_hum is True


# ==============================================================================
# 2. VOCALIZAÇÕES PURAS VS. FUSÃO COM FALA ARTICULADA E RESPIRAÇÃO TURBULENTA
# ==============================================================================
def test_speech_gate_discards_pure_moans_even_with_vocal_formants():
    """
    Mesmo quando o áudio tem formantes vocais reais (300–3400Hz), um gemido ou ofego puro
    sem palavras articuladas deve ser descartado como NON_SPEECH.
    """
    sr = 16000
    t = np.linspace(0, 0.8, int(0.8 * sr), endpoint=False)
    vocal_formant_audio = (0.25 * np.sin(2 * np.pi * 750 * t) + 0.15 * np.sin(2 * np.pi * 1500 * t)).astype(np.float32)

    pure_moans = ["あああ", "はぁはぁ", "んっんっ", "あぁん", "ふぅ…ふぅ…", "うぐぅ"]
    for moan in pure_moans:
        assert is_pure_non_lexical_vocalization(moan) is True
        seg = TranscriptionSegment(
            id=1,
            start=0.0,
            end=0.8,
            text=moan,
            avg_logprob=-0.50,
            no_speech_prob=0.15,
            confidence_score=0.70,
        )
        decision = SpeechGate.evaluate(seg, audio_slice=vocal_formant_audio, sample_rate=sr)
        assert decision == GateDecision.NON_SPEECH, f"Gemido puro '{moan}' com formantes deveria ser NON_SPEECH!"


def test_speech_gate_preserves_moan_fused_with_real_speech():
    """
    Fusão de gemido/respiração com palavra real ('あっ、ダメ…', 'はぁ…気持ちいい', 'んっ、もっと')
    JAMAIS deve ser descartada.
    """
    sr = 16000
    t = np.linspace(0, 0.9, int(0.9 * sr), endpoint=False)
    voice_audio = (0.12 * np.sin(2 * np.pi * 900 * t) + 0.08 * np.sin(2 * np.pi * 2200 * t)).astype(np.float32)

    fused_utterances = ["あっ、ダメ…", "はぁ…気持ちいい", "んっ、もっと", "あっ、イっちゃう", "ふぅ…恥ずかしい"]
    for phrase in fused_utterances:
        assert is_pure_non_lexical_vocalization(phrase) is False
        assert contains_real_lexical_content(phrase) is True
        seg = TranscriptionSegment(
            id=2,
            start=0.0,
            end=0.9,
            text=phrase,
            avg_logprob=-0.80,
            no_speech_prob=0.25,
            confidence_score=0.65,
        )
        decision = SpeechGate.evaluate(seg, audio_slice=voice_audio, sample_rate=sr)
        assert decision == GateDecision.SPEECH, f"Fala fundida '{phrase}' foi indevidamente bloqueada!"


def test_spectral_analyzer_detects_turbulent_breath_noise():
    """Ruído turbulento banda-larga de respiração em médias-altas deve ser identificado."""
    rng = np.random.default_rng(42)
    sr = 16000
    raw_noise = rng.normal(0.0, 0.05, sr).astype(np.float32)
    # Filtrar para banda turbulenta de respiração (2800–6200 Hz)
    spec = np.fft.rfft(raw_noise)
    freqs = np.fft.rfftfreq(sr, d=1.0 / sr)
    mask = (freqs >= 2800.0) & (freqs <= 6200.0)
    spec[~mask] = 0.0
    breath_audio = np.fft.irfft(spec, n=sr).astype(np.float32)

    profile = SpectralAnalyzer.analyze_slice(breath_audio, sample_rate=sr)
    assert profile.breath_noise_ratio > 0.70
    assert profile.is_likely_breath_noise is True
    assert profile.has_voice_formants is False


# ==============================================================================
# 3. REPETIÇÕES ENFÁTICAS, ALONGAMENTO DE VOGAIS E CONTRAÇÕES FONÉTICAS
# ==============================================================================
@pytest.mark.parametrize("emphatic_phrase", [
    "ダメダメダメ",
    "まってまってまって",
    "イクイクイク",
    "やめてやめてやめて",
    "もっともっともっと",
    "やだやだやだ",
    "すごいすごいすごい",
    "気持ちい〜〜〜〜",
    "ダメーーーー",
])
def test_repetition_and_hallucination_preserve_jav_emphatic_speech(emphatic_phrase):
    """Repetições enfáticas naturais (2–4x) e alongamentos expressivos em palavras reais são preservados."""
    is_rep, _ = RepetitionDetector.is_extreme_repetition(emphatic_phrase)
    assert is_rep is False, f"Expressão enfática legítima '{emphatic_phrase}' foi rejeitada como loop!"

    seg = TranscriptionSegment(id=3, start=1.0, end=2.8, text=emphatic_phrase, avg_logprob=-0.35, no_speech_prob=0.10)
    assert HallucinationDetector.is_hallucination(seg, language="ja") is False


def test_repetition_detector_still_blocks_runaway_whisper_loops():
    """Loops degenerados (5+ repetições mecânicas ou caracteres sem sentido) continuam bloqueados."""
    runaway_loops = [
        "ダメダメダメダメダメダメ",
        "ららららららららら",
        "ああああああああ",
        "あ〜〜〜〜〜〜〜〜〜〜",
    ]
    for loop in runaway_loops:
        is_rep, _ = RepetitionDetector.is_extreme_repetition(loop)
        assert is_rep is True, f"Loop degenerado '{loop}' deveria ter sido rejeitado!"


# ==============================================================================
# 4. VOCABULÁRIO EXPLÍCITO, MICROFALAS, HOMÓFONOS E VALIDAÇÃO JAPONESA
# ==============================================================================
@pytest.mark.parametrize("term", [
    "ちんこ", "ちんぽ", "まんこ", "おっぱい", "乳首", "クリ", "ザーメン",
    "濡れてる", "入ってる", "中出し", "顔射", "フェラ", "奥まで",
    "イっちゃう", "イキそう", "気持ちい", "だめっ！", "まってー", "やめてっ",
    "恥ずかしい", "お願い", "許して",
])
def test_microsegment_and_validator_accept_jav_vocabulary_and_contractions(term):
    """Vocabulário explícito, contrações fonéticas e termos pragmáticos devem ser aceitos."""
    seg = TranscriptionSegment(
        id=4,
        start=10.0,
        end=10.40,
        text=term,
        confidence_score=0.44,  # Fala sussurrada/ofegante com confiança moderada
        no_speech_prob=0.30,
        avg_logprob=-0.75,
    )
    is_valid, reason = MicroSegmentValidator.validate(seg, language="ja")
    assert is_valid is True, f"Termo legítimo '{term}' rejeitado por {reason}"
    assert JapaneseTranscriptValidator.is_natural_casual_or_dialect(term) is True


def test_japanese_validator_flags_classic_jav_asr_homophones_and_allows_breath_sokuon():
    """Homófonos típicos de erro do Whisper são sinalizados para revisão; 'っ、ダメ' ofegante é aceito."""
    # Erro clássico de homófono -> deve sinalizar suspeita para revisão contextual do LLM
    seg_homophone = TranscriptionSegment(id=5, start=1.0, end=2.5, text="中田氏して")
    validated_h = JapaneseTranscriptValidator.validate_segment(seg_homophone)
    assert validated_h.is_suspicious is True
    assert len(detect_jav_homophone_anomalies("中田氏して")) >= 1

    # Fala entrecortada pela respiração começando com っ seguida de palavra real -> não é erro anômalo
    seg_breath = TranscriptionSegment(id=6, start=3.0, end=4.0, text="っ、ダメ…まって")
    validated_b = JapaneseTranscriptValidator.validate_segment(seg_breath)
    assert not any("sokuon" in r.lower() for r in validated_b.suspicion_reasons)


def test_jav_prompt_and_hotwords_configured():
    assert len(JAV_INITIAL_PROMPT) > 20
    for kw in ["中出し", "顔射", "フェラ", "イっちゃう", "気持ちいい", "乳首", "待って"]:
        assert kw in JAV_HOTWORDS


# ==============================================================================
# 5. SOBREPOSIÇÃO VOCAL SIMULTÂNEA (SEÇÃO 5)
# ==============================================================================
def test_overlap_resolver_preserves_distinct_simultaneous_dialogue():
    """Falas simultâneas distintas de 2 participantes devem ser preservadas como diálogo em vez de apagadas."""
    seg_a = TranscriptionSegment(
        id=10,
        start=10.0,
        end=14.0,
        text="そこ、気持ちいい？",
        confidence_score=0.90,
    )
    seg_b = TranscriptionSegment(
        id=11,
        start=11.0,
        end=12.5,
        text="うん、すごくいい！",
        confidence_score=0.82,
    )

    resolved = OverlapResolver.resolve_overlaps([seg_a, seg_b])
    assert len(resolved) == 1
    assert "そこ、気持ちいい？" in resolved[0].final_text
    assert "うん、すごくいい！" in resolved[0].final_text
    assert "\n" in resolved[0].final_text


# ==============================================================================
# 6. ZUMBIDOS MECÂNICOS (VIBRADORES/MOTORES) E ANÚNCIOS DISTANTES (SEÇÃO 6)
# ==============================================================================
def test_stationary_hum_detection_suppression_and_coverage_map_filtering():
    """
    Zumbido mecânico contínuo (150Hz) deve ser:
    1) Detectado pelo SpectralAnalyzer como has_mechanical_hum;
    2) Atenuado por VocalSeparator.suppress_stationary_hum preservando voz em 1000Hz;
    3) Ignorado pelo SpeechCoverageMap para não gerar recovery passes falsos.
    """
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    hum_only = (0.15 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)

    # 1. Detecção espectral
    prof = SpectralAnalyzer.analyze_slice(hum_only, sample_rate=sr)
    assert prof.has_mechanical_hum is True
    assert prof.has_voice_formants is False

    # 2. Coverage map não deve gerar gap falso de fala para zumbido puro de vibrador
    gaps = SpeechCoverageMap.find_uncovered_speech_gaps(
        audio_data=hum_only,
        segments=[],
        chunk_start_sec=0.0,
        noise_floor_rms=0.002,
    )
    assert len(gaps) == 0

    # 3. Supressão estacionária deve reduzir energia em 150Hz preservando voz transiente em 1000Hz
    voice_burst = np.zeros_like(hum_only)
    voice_burst[sr // 2: sr] = (0.20 * np.sin(2 * np.pi * 1000 * t[sr // 2: sr])).astype(np.float32)
    mixed = hum_only + voice_burst
    cleaned = VocalSeparator.suppress_stationary_hum(mixed, sample_rate=sr)

    # Medir energia da banda 130–170Hz antes vs. depois
    freqs = np.fft.rfftfreq(len(mixed), d=1.0 / sr)
    hum_bins = (freqs >= 130.0) & (freqs <= 170.0)
    voice_bins = (freqs >= 950.0) & (freqs <= 1050.0)

    p_before = np.abs(np.fft.rfft(mixed)) ** 2
    p_after = np.abs(np.fft.rfft(cleaned)) ** 2

    hum_reduction_ratio = float(np.sum(p_after[hum_bins]) / np.sum(p_before[hum_bins]))
    voice_preservation_ratio = float(np.sum(p_after[voice_bins]) / np.sum(p_before[voice_bins]))

    assert hum_reduction_ratio < 0.45, f"Zumbido mecânico deveria ter sido atenuado (ratio={hum_reduction_ratio:.2f})"
    assert voice_preservation_ratio > 0.85, f"Voz humana deveria ter sido preservada (ratio={voice_preservation_ratio:.2f})"


def test_distant_public_transport_announcement_filtered_while_dialogue_kept():
    """Anúncio formal distante de trem/metrô com baixo SNR é filtrado; diálogo real sobre trem é preservado."""
    announcement = "まもなく電車が参ります。黄色い点字ブロックの内側でお待ちください。"
    assert is_distant_background_announcement(announcement) is True

    seg_bg = TranscriptionSegment(
        id=20,
        start=5.0,
        end=9.0,
        text=announcement,
        no_speech_prob=0.40,
        avg_logprob=-0.75,
        acoustic_score=0.008,
    )
    assert HallucinationDetector.is_hallucination(seg_bg, language="ja") is True

    # Diálogo principal real mencionando trem nunca deve ser filtrado
    seg_fg = TranscriptionSegment(
        id=21,
        start=10.0,
        end=12.5,
        text="満員列車に乗りました",
        no_speech_prob=0.02,
        avg_logprob=-0.15,
        acoustic_score=0.08,
    )
    assert HallucinationDetector.is_hallucination(seg_fg, language="ja") is False


# ==============================================================================
# 7. PESOS DE CONFIANÇA CALIBRADOS E CONTROLES DA UI
# ==============================================================================
def test_confidence_analyzer_jav_weights_favor_word_probs_over_no_speech_noise():
    """No perfil JAV, fala sussurrada com palavras claras e no_speech_prob moderado mantém boa confiança."""
    words = [
        WordTiming(word="気持ち", start=0.0, end=0.5, probability=0.92),
        WordTiming(word="いい", start=0.5, end=0.9, probability=0.90),
    ]
    seg = TranscriptionSegment(
        id=30,
        start=0.0,
        end=0.9,
        text="気持ちいい",
        words=words,
        avg_logprob=-0.50,
        no_speech_prob=0.48,  # Inflado por sussurro/respiração
        compression_ratio=1.2,
    )

    prev_profile = FEATURE_FLAGS.content_profile
    try:
        FEATURE_FLAGS.content_profile = "jav"
        eval_jav = ConfidenceAnalyzer.evaluate_segment(seg, language="ja")
        score_jav = eval_jav.confidence_score

        FEATURE_FLAGS.content_profile = "general"
        eval_gen = ConfidenceAnalyzer.evaluate_segment(seg, language="ja")
        score_gen = eval_gen.confidence_score

        assert score_jav > score_gen
        assert score_jav >= 0.72
    finally:
        FEATURE_FLAGS.content_profile = prev_profile


def test_main_window_exposes_jav_profile_and_dsp_controls():
    """MainWindow deve expor o seletor de perfil JAV/Geral e os checkboxes de DSP."""
    app = QApplication.instance() or QApplication([])
    window = MainWindow()

    assert hasattr(window, "combo_profile")
    assert hasattr(window, "chk_hum_suppression")
    assert hasattr(window, "chk_vocal_sep")

    # Para Japonês (índice 0), perfil padrão deve ser "jav"
    assert window.combo_profile.currentData() == "jav"

    # Ao trocar idioma para Inglês, perfil ajusta automaticamente para "general"
    en_idx = window.combo_lang.findData("en")
    assert en_idx >= 0
    window.combo_lang.setCurrentIndex(en_idx)
    assert window.combo_profile.currentData() == "general"

    # Voltando para Japonês, retorna para "jav"
    ja_idx = window.combo_lang.findData("ja")
    window.combo_lang.setCurrentIndex(ja_idx)
    assert window.combo_profile.currentData() == "jav"

    window.close()
