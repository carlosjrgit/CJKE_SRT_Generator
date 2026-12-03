"""
Suíte completa de testes da Arquitetura v2 limpa:
1. Silero VAD v6 ONNX (SileroVADSegmenter)
2. Motor ASR v2 (Kotoba-Whisper v2.0 / Whisper com Silero VAD, no_speech_prob real, sem hotword leaks)
3. Segmentação japonesa protegida por MeCab (nunca corta '紹介' ou 'マッサージ' ao meio nem inicia linha 2 com '?')
4. Tradutor SRT Blindado via API (JSON estrito, bloqueio de roteiro/coreano/chinês/meta-respostas, retry cirúrgico)
5. Interface gráfica v2 (seleção automática Kotoba-Whisper v2.0 para JA + painel de tradução API)
6. Filtros limpos (gemidos puros descartados, fusão com fala preservada, repetições enfáticas preservadas)
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core.config import AVAILABLE_ASR_MODELS, DEFAULT_MODEL_BY_LANG, FEATURE_FLAGS
from japanese.jav_profile import is_pure_non_lexical_vocalization, is_legitimate_emphatic_repetition
from subtitles.models import SubtitleBlock, TranscriptionSegment, WordTiming
from subtitles.overlap_resolver import OverlapResolver
from subtitles.segmenter import SubtitleSegmenter
from transcription.engine import WhisperEngine
from transcription.repetition_detector import RepetitionDetector
from transcription.vad_segmenter import SileroVADSegmenter, SpeechWindow
from translation.api_translator import SRTApiTranslator, TranslationConfig, TranslationGuard
from ui.main_window import MainWindow


# ==============================================================================
# 1. SILERO VAD v6 (ONNX)
# ==============================================================================
def test_silero_vad_ignores_pure_silence():
    """Silêncio absoluto não deve gerar nenhuma janela de fala."""
    silence = np.zeros(16000 * 3, dtype=np.float32)
    windows = SileroVADSegmenter.extract_speech_windows(silence, sample_rate=16000)
    assert windows == []


def test_silero_vad_merges_close_bursts_and_respects_max_window():
    """Micro-rajadas próximas (< merge_gap_sec) são agrupadas respeitando max_merged_window_sec."""
    fake_audio = np.full(16000 * 30, 0.05, dtype=np.float32)
    raw_vad_output = [
        {"start": 16000 * 1, "end": 16000 * 3},    # 1s - 3s
        {"start": int(16000 * 3.2), "end": 16000 * 6},  # gap 0.2s -> deve mesclar (1s - 6s)
        {"start": 16000 * 10, "end": 16000 * 14},  # gap 4.0s -> janela separada (10s - 14s)
    ]

    with patch("faster_whisper.vad.get_speech_timestamps", return_value=raw_vad_output):
        windows = SileroVADSegmenter.extract_speech_windows(
            fake_audio, sample_rate=16000, merge_gap_sec=0.35, max_merged_window_sec=18.0
        )

    assert len(windows) == 2
    assert windows[0].start_sec == pytest.approx(1.0)
    assert windows[0].end_sec == pytest.approx(6.0)
    assert windows[1].start_sec == pytest.approx(10.0)
    assert windows[1].end_sec == pytest.approx(14.0)


# ==============================================================================
# 2. MOTOR ASR v2 (KOTOBA-WHISPER v2.0 + SILERO VAD + FILTROS LIMPOS)
# ==============================================================================
def test_kotoba_model_default_for_japanese_and_cache_detection(tmp_path):
    """Japonês usa kotoba-tech/kotoba-whisper-v2.0-faster por padrão; detecção de cache funciona com '/'."""
    assert DEFAULT_MODEL_BY_LANG["ja"] == "kotoba-tech/kotoba-whisper-v2.0-faster"
    assert DEFAULT_MODEL_BY_LANG["ja"] in AVAILABLE_ASR_MODELS

    fake_cache = tmp_path / "models--kotoba-tech--kotoba-whisper-v2.0-faster"
    fake_cache.mkdir()
    assert WhisperEngine._is_model_cached("kotoba-tech/kotoba-whisper-v2.0-faster", tmp_path) is True
    assert WhisperEngine._is_model_cached("nonexistent-org/nonexistent-model", tmp_path) is False


def test_engine_v2_silero_vad_maps_timestamps_and_filters_noise():
    """
    Motor v2 deve:
    1. Mapear timestamps locais da janela Silero VAD para o tempo do chunk;
    2. Descartar ruído real (no_speech_prob alto + logprob ruim) e gemidos puros;
    3. Preservar fala legítima e fusão de gemido com fala;
    4. Nunca passar hotwords por padrão (evita vazamento literal).
    """
    engine = WhisperEngine(model_size_or_path="kotoba-tech/kotoba-whisper-v2.0-faster")
    mock_model = MagicMock()

    seg_good = SimpleNamespace(
        id=1, start=0.2, end=1.8, text="あっ、待って気持ちいい。",
        words=[SimpleNamespace(word="あっ、待って気持ちいい。", start=0.2, end=1.8, probability=0.90)],
        no_speech_prob=0.05, avg_logprob=-0.25, compression_ratio=1.1,
    )
    seg_pure_moan = SimpleNamespace(
        id=2, start=2.0, end=2.8, text="はぁはぁ",
        words=[], no_speech_prob=0.20, avg_logprob=-0.60, compression_ratio=1.2,
    )
    seg_noise = SimpleNamespace(
        id=3, start=3.0, end=4.0, text="テスト",
        words=[], no_speech_prob=0.88, avg_logprob=-1.20, compression_ratio=1.0,
    )

    mock_model.transcribe.return_value = ([seg_good, seg_pure_moan, seg_noise], MagicMock())
    engine._model = mock_model

    fake_audio = np.full(16000 * 15, 0.05, dtype=np.float32)
    fake_win = [SpeechWindow(start_sample=16000 * 5, end_sample=16000 * 10, sample_rate=16000)]

    with patch("transcription.vad_segmenter.SileroVADSegmenter.extract_speech_windows", return_value=fake_win):
        segs = engine.transcribe_chunk(fake_audio, language="ja")

    assert len(segs) == 1
    assert segs[0].text == "あっ、待って気持ちいい。"
    assert segs[0].start == pytest.approx(5.2, abs=0.05)
    assert segs[0].end == pytest.approx(6.8, abs=0.05)

    # Confirmar que Kotoba roda limpo: sem hotwords, sem initial_prompt e sem word_timestamps (evita segfault 0xC0000005)
    kwargs = mock_model.transcribe.call_args[1]
    assert "hotwords" not in kwargs
    assert kwargs["initial_prompt"] is None
    assert kwargs["word_timestamps"] is False
    assert kwargs["condition_on_previous_text"] is False


# ==============================================================================
# 3. SEGMENTAÇÃO JAPONESA COM MECAB (SEM CORTAR PALAVRAS AO MEIO)
# ==============================================================================
def test_segmenter_never_splits_japanese_words_mid_word():
    """
    Corrige diretamente os cortes encontrados em exemplo.mp4:
    - '紹介' nunca pode virar '紹' | '介'
    - 'マッサージ' nunca pode virar 'マッサ' | 'ージ'
    - '?' nunca pode iniciar a linha 2
    """
    segmenter = SubtitleSegmenter(language_code="ja")

    # Caso 1: 'マッサージ' numa frase longa sem pontuação
    wrapped = segmenter._wrap_cjk_text("やっぱたまにお兄ちゃんにもマッサージほんまにたまにするんです")
    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert "マッサージ" in lines[0] or "マッサージ" in lines[1], f"Palavra cortada ao meio: {wrapped!r}"

    # Caso 2: '?' ASCII não pode ir para o início da linha 2
    wrapped_q = segmenter._wrap_cjk_text("基本はマッサージだけなんですか?フェイシャルとか脱毛とか")
    lines_q = wrapped_q.splitlines()
    assert len(lines_q) == 2
    assert not lines_q[1].startswith("?"), f"Pontuação órfã na linha 2: {wrapped_q!r}"

    # Caso 3: _split_segment_by_words com subwords BPE quebrando '紹介' ('紹', '介')
    bpe_tokens = [
        ("えっと", 0.0, 0.4), ("女性", 0.4, 0.8), ("専用", 0.8, 1.2), ("だった", 1.2, 1.6),
        ("んですけど", 1.6, 2.2), ("男性は", 2.2, 2.7), ("えっと", 2.7, 3.1),
        ("基本", 3.1, 3.5), ("的には", 3.5, 4.0), ("完全", 4.0, 4.4), ("予約制", 4.4, 4.9),
        ("なので", 4.9, 5.4), ("紹", 5.4, 5.6), ("介", 5.6, 5.8), ("のみ", 5.8, 6.2),
        ("受付て", 6.2, 6.8), ("今後", 6.8, 7.2), ("一般", 7.2, 7.6), ("予約", 7.6, 8.0),
    ]
    words = [WordTiming(word=w, start=s, end=e, probability=0.9) for w, s, e in bpe_tokens]
    seg = TranscriptionSegment(id=1, start=0.0, end=8.0, text="".join(w for w, _, _ in bpe_tokens), words=words)

    sub_blocks = segmenter._split_segment_by_words(seg)
    combined_blocks = [sb["text"] for sb in sub_blocks]
    assert any("紹介" in t for t in combined_blocks), f"'紹介' foi cortado entre blocos: {combined_blocks}"


# ==============================================================================
# 4. TRADUTOR SRT BLINDADO VIA API E VALIDADOR ANTI-ALUCINAÇÃO
# ==============================================================================
@pytest.mark.parametrize("bad_translation", [
    "(Man) Olha, tá tão quente aqui fora!\n(Woman) Sim, muito quente!",
    "**CENA 1:**\n(EXT. RUA - DIA)\n**HOMEM:** Nossa!",
    "[00:00:00] – Nossa, tá tão quente!",
    "(The translation of this line is not possible due to its nonsensical nature.)",
    "Como você quer que eu traduza essa cena?",
    "두 사람, 남자는 좀 더 주도권을 가지고",
    "(轻笑)\nアハハハ",
    "太ー",
    "Linha 1\nLinha 2\nLinha 3",
    "a" * 150,  # Expansão absurda para 'うん'
])
def test_translation_guard_blocks_all_hallucination_classes(bad_translation):
    """TranslationGuard deve bloquear 100% das classes de alucinação vistas em exemplo.srt."""
    ok, reason = TranslationGuard.validate_line("うん", bad_translation, target_lang="pt-BR")
    assert ok is False
    assert reason is not None


def test_api_translator_batch_with_surgical_retry_and_fallback():
    """Tradutor em lote traduz normalmente os blocos válidos e faz retry cirúrgico só no bloco corrompido."""
    blocks = [
        SubtitleBlock(index=1, start=0.0, end=2.0, text="こんばんは、村田です。"),
        SubtitleBlock(index=2, start=2.1, end=3.5, text="うん"),
        SubtitleBlock(index=3, start=3.6, end=5.5, text="めちゃくちゃ暑かったですね。"),
    ]

    cfg = TranslationConfig(provider="openrouter", api_key="test-key", batch_size=25)
    translator = SRTApiTranslator(cfg)

    # Lote inicial retorna bloco #2 corrompido com roteiro; retry isolado devolve tradução limpa!
    batch_json = json.dumps({
        "translations": {
            "1": "Boa noite, sou o Murata.",
            "2": "(Man) Olha, tá quente!\n(Woman) Sim!\n(Man) Café temático!",
            "3": "Estava um calor absurdo, né?",
        }
    }, ensure_ascii=False)
    retry_json = json.dumps({"translations": {"2": "Sim."}}, ensure_ascii=False)

    with patch.object(translator, "_call_llm_json", side_effect=[batch_json, retry_json]) as mock_call:
        result, stats = translator.translate_blocks(blocks)

    assert len(result) == 3
    assert result[0].text == "Boa noite, sou o Murata."
    assert result[1].text == "Sim."
    assert result[2].text == "Estava um calor absurdo, né?"
    assert stats["retried"] == 1
    assert stats["fallbacks"] == 0
    assert mock_call.call_count == 2


# ==============================================================================
# 5. FILTROS LIMPOS DE REPETIÇÃO, VOCALIZAÇÃO E SOBREPOSIÇÃO
# ==============================================================================
def test_clean_filters_preserve_emphatic_and_fused_speech_while_blocking_loops():
    assert is_pure_non_lexical_vocalization("はぁはぁ") is True
    assert is_pure_non_lexical_vocalization("あっ、ダメ…") is False
    assert is_legitimate_emphatic_repetition("ダメダメダメ") is True
    assert RepetitionDetector.is_extreme_repetition("ダメダメダメ")[0] is False
    assert RepetitionDetector.is_extreme_repetition("らららららららら")[0] is True

    # Sobreposição simultânea de 2 falas distintas preservada
    s1 = TranscriptionSegment(id=1, start=10.0, end=14.0, text="そこ気持ちいい？", confidence_score=0.90)
    s2 = TranscriptionSegment(id=2, start=11.0, end=12.5, text="うん、すごい！", confidence_score=0.85)
    resolved = OverlapResolver.resolve_overlaps([s1, s2])
    assert len(resolved) == 1
    assert "そこ気持ちいい？" in resolved[0].final_text
    assert "うん、すごい！" in resolved[0].final_text


# ==============================================================================
# 6. INTERFACE GRÁFICA v2 (MODELO ASR + PAINEL DE TRADUÇÃO API)
# ==============================================================================
def test_main_window_v2_model_auto_selection_and_translation_panel():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()

    assert hasattr(window, "combo_model")
    assert hasattr(window, "chk_vocal_sep")
    assert hasattr(window, "chk_translate")
    assert hasattr(window, "translation_panel")

    # Padrão para Japonês: Kotoba-Whisper v2.0
    assert window.combo_model.currentData() == "kotoba-tech/kotoba-whisper-v2.0-faster"
    assert window.translation_panel.isHidden() is True

    # Trocar idioma para Inglês muda automaticamente para large-v3-turbo
    en_idx = window.combo_lang.findData("en")
    window.combo_lang.setCurrentIndex(en_idx)
    assert window.combo_model.currentData() == "large-v3-turbo"

    # Voltar para Japonês restaura Kotoba-Whisper v2.0
    ja_idx = window.combo_lang.findData("ja")
    window.combo_lang.setCurrentIndex(ja_idx)
    assert window.combo_model.currentData() == "kotoba-tech/kotoba-whisper-v2.0-faster"

    # Marcar tradução exibe o painel de configuração da API
    window.chk_translate.setChecked(True)
    assert window.translation_panel.isHidden() is False

    window.close()
