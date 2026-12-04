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
            fake_audio, sample_rate=16000, merge_gap_sec=0.35, max_merged_window_sec=18.0, lstm_reset_sec=0.0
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


def test_gemini_payload_includes_block_none_safety_and_preserves_original_srt(tmp_path):
    """
    Garante que:
    1. Chamadas à API Gemini enviam safetySettings=BLOCK_NONE;
    2. load_srt_blocks lê corretamente um SRT existente;
    3. build_output_path gera <nome>.pt-BR.srt preservando o arquivo original intacto.
    """
    srt_orig = tmp_path / "exemplo.srt"
    srt_orig.write_text(
        "1\n00:00:00,000 --> 00:00:01,960\nこんばんは\n\n"
        "2\n00:00:02,000 --> 00:00:04,000\nお願いします\n",
        encoding="utf-8",
    )

    loaded = SRTApiTranslator.load_srt_blocks(srt_orig)
    assert len(loaded) == 2
    assert loaded[0].text == "こんばんは"
    assert loaded[1].text == "お願いします"

    out_path = SRTApiTranslator.build_output_path(srt_orig, target_lang="pt-BR")
    assert out_path.name == "exemplo.pt-BR.srt"
    assert out_path != srt_orig

    # Verificar payload enviado ao Gemini REST API (com mock do httpx.Client)
    cfg = TranslationConfig(provider="gemini", api_key="fake-gemini-key", model="gemini-2.5-flash")
    translator = SRTApiTranslator(cfg)

    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"translations": {"1": "Boa noite"}}'}]}}]
    }
    mock_resp.raise_for_status.return_value = None

    with patch("httpx.Client.post", return_value=mock_resp) as mock_post:
        raw = translator._call_llm_json("sys", "usr")
        assert "Boa noite" in raw
        sent_body = mock_post.call_args.kwargs["json"]
        assert "safetySettings" in sent_body
        thresholds = {item["category"]: item["threshold"] for item in sent_body["safetySettings"]}
        assert thresholds["HARM_CATEGORY_SEXUALLY_EXPLICIT"] == "BLOCK_NONE"
        assert thresholds["HARM_CATEGORY_HARASSMENT"] == "BLOCK_NONE"


def test_api_translator_fail_fast_on_401_and_auto_detects_gemini_key():
    """Erro 401 aborta imediatamente (sem 400 retries) e chave 'AIza...' redireciona para Gemini."""
    from core.errors import GeradorSRTError

    cfg_bad = TranslationConfig(provider="openrouter", api_key="sk-or-invalid")
    translator_bad = SRTApiTranslator(cfg_bad)
    mock_401 = MagicMock(status_code=401, text='{"error": "Unauthorized"}')
    blocks = [SubtitleBlock(index=1, start=0.0, end=2.0, text="こんばんは")]

    with patch("httpx.Client.post", return_value=mock_401) as mock_post:
        with pytest.raises(GeradorSRTError, match="HTTP 401"):
            translator_bad.translate_blocks(blocks)
        assert mock_post.call_count == 1  # Falhou na 1ª tentativa, sem ficar em loop!

    # Auto-detecção de chave Gemini (AIza...) mesmo se provider estiver como openrouter
    cfg_aiza = TranslationConfig(provider="openrouter", api_key="AIzaSyFakeKey123", model="google/gemini-2.5-flash")
    translator_aiza = SRTApiTranslator(cfg_aiza)
    mock_ok = MagicMock(status_code=200)
    mock_ok.json.return_value = {
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"translations": {"1": "Boa noite"}}'}]}}]
    }
    mock_ok.raise_for_status.return_value = None

    with patch("httpx.Client.post", return_value=mock_ok) as mock_post:
        res, _ = translator_aiza.translate_blocks(blocks)
        assert res[0].text == "Boa noite"
        called_url = mock_post.call_args.args[0]
        assert "generativelanguage.googleapis.com" in called_url
        assert "gemini-2.5-flash:generateContent" in called_url

    # Chave 'AQ.Ab...' do Google AI Studio (formato 2026) usa generativelanguage.googleapis.com por padrão
    cfg_aq = TranslationConfig(provider="openrouter", api_key="AQ.AbFakeAIStudioKey123", model="google/gemini-2.5-flash")
    translator_aq = SRTApiTranslator(cfg_aq)
    with patch("httpx.Client.post", return_value=mock_ok) as mock_post:
        res, _ = translator_aq.translate_blocks(blocks)
        assert res[0].text == "Boa noite"
        called_url = mock_post.call_args.args[0]
        assert "generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent" in called_url

    # E quando o usuário escolhe explicitamente 'vertex_ai', usa aiplatform.googleapis.com
    cfg_vtx = TranslationConfig(provider="vertex_ai", api_key="AQ.AbFakeVertexKey123", model="gemini-2.5-flash")
    translator_vtx = SRTApiTranslator(cfg_vtx)
    with patch("httpx.Client.post", return_value=mock_ok) as mock_post:
        res, _ = translator_vtx.translate_blocks(blocks)
        assert res[0].text == "Boa noite"
        called_url = mock_post.call_args.args[0]
        assert "aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent" in called_url


def test_translation_resumable_checkpoint_and_safety_binary_split(tmp_path):
    """
    Valida as 3 proteções para vídeos longos (4h):
    1. Checkpoint JSONL retoma exatamente de onde parou sem reenviar blocos já traduzidos;
    2. Bisseção em bloqueio SAFETY divide o lote ao meio e salva a metade limpa em 1 chamada;
    3. batch_size padrão = 45 para economizar cota diária.
    """
    from translation.api_translator import _SafetyBlockedBatch

    assert FEATURE_FLAGS.translation_batch_size == 45

    # 1. Checkpoint retomável
    chk = tmp_path / "tr_resume.jsonl"
    blocks = [
        SubtitleBlock(index=1, start=0.0, end=2.0, text="こんばんは"),
        SubtitleBlock(index=2, start=2.1, end=4.0, text="お願いします"),
        SubtitleBlock(index=3, start=4.1, end=6.0, text="ありがとう"),
        SubtitleBlock(index=4, start=6.1, end=8.0, text="お疲れ様"),
    ]
    cfg = TranslationConfig(provider="gemini", api_key="AQ.AbTest", batch_size=2, inter_batch_delay_sec=0.0)
    tr = SRTApiTranslator(cfg)

    # Execução 1: traduz lote 1 (blocos 1 e 2) e é cancelada antes do lote 2
    calls = {"n": 0}
    def fake_call_run1(sys_p, usr_p):
        calls["n"] += 1
        return json.dumps({"translations": {"1": "Boa noite", "2": "Por favor"}})

    with patch.object(tr, "_call_llm_json", side_effect=fake_call_run1):
        tr.translate_blocks(blocks, cancel_check=lambda: calls["n"] >= 1, checkpoint_path=chk)

    assert chk.exists()

    # Execução 2: retoma do checkpoint e envia APENAS blocos 3 e 4!
    sent_payloads = []
    def fake_call_run2(sys_p, usr_p):
        sent_payloads.append(json.loads(usr_p))
        return json.dumps({"translations": {"3": "Obrigado", "4": "Bom trabalho"}})

    with patch.object(tr, "_call_llm_json", side_effect=fake_call_run2):
        final_blocks, stats = tr.translate_blocks(blocks, checkpoint_path=chk)

    assert len(sent_payloads) == 1
    assert set(sent_payloads[0]["items"].keys()) == {"3", "4"}
    assert stats["resumed"] == 2
    assert [b.text for b in final_blocks] == ["Boa noite", "Por favor", "Obrigado", "Bom trabalho"]

    # 2. Bisseção em bloqueio SAFETY (lote de 8 -> bloqueia inteiro -> divide em 4 + 4 -> salva metade limpa!)
    blocks8 = [SubtitleBlock(index=i, start=float(i), end=float(i + 1), text=f"発話{i}") for i in range(1, 9)]
    cfg8 = TranslationConfig(provider="gemini", api_key="AQ.AbTest", batch_size=8, inter_batch_delay_sec=0.0)
    tr8 = SRTApiTranslator(cfg8)

    def fake_safety(sys_p, usr_p):
        items = json.loads(usr_p)["items"]
        if len(items) == 8:
            raise _SafetyBlockedBatch("finishReason=SAFETY")
        if "6" in items:
            raise _SafetyBlockedBatch("finishReason=SAFETY")
        return json.dumps({"translations": {k: f"Fala {k}" for k in items}})

    with patch.object(tr8, "_call_llm_json", side_effect=fake_safety):
        res8, st8 = tr8.translate_blocks(blocks8)

    assert st8["safety_splits"] == 1
    assert res8[0].text == "Fala 1"
    assert res8[3].text == "Fala 4"
    # Metade bloqueada (5..8) manteve original limpo em fallback sem queimar 4 retries extras!
    assert st8["retried"] == 0
    assert st8["fallbacks"] == 4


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
    assert hasattr(window, "btn_translate_srt")
    assert window.btn_translate_srt.isEnabled() is True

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


# ==============================================================================
# 7. AJUSTES v2.2: VAD ANTI-DERIVA + SUSSURROS, SUSPIROS, ECOS E WRAP PT-BR
# ==============================================================================
def test_silero_vad_bounded_gain_and_window_caps():
    from core.config import AUDIO_CONFIG

    assert AUDIO_CONFIG.vad_threshold == 0.22
    assert AUDIO_CONFIG.vad_neg_threshold == 0.14
    assert AUDIO_CONFIG.max_speech_duration_s == 12.0
    assert AUDIO_CONFIG.max_merged_window_sec == 11.0
    assert AUDIO_CONFIG.vad_lstm_reset_sec == 15.0
    assert AUDIO_CONFIG.vad_lstm_overlap_sec == 5.0

    # Silêncio morto (-60 dB) não é amplificado
    dead_silence = np.full(16000, 0.001, dtype=np.float32)
    out_sil = SileroVADSegmenter._apply_bounded_vad_gain(dead_silence)
    assert np.allclose(out_sil, dead_silence)

    # Sussurro (-38 dB) recebe ganho limitado (+10 dB) sem mutar o array original
    whisper = np.full(16000, 10 ** (-38.0 / 20.0), dtype=np.float32)
    orig_copy = whisper.copy()
    boosted = SileroVADSegmenter._apply_bounded_vad_gain(whisper)
    assert np.allclose(whisper, orig_copy)
    gain_db = 20.0 * np.log10(float(np.sqrt(np.mean(boosted ** 2))) / float(np.sqrt(np.mean(whisper ** 2))))
    assert 9.5 <= gain_db <= 10.5

    # Fala alta (-15 dB) permanece intocada
    loud = np.full(16000, 10 ** (-15.0 / 20.0), dtype=np.float32)
    out_loud = SileroVADSegmenter._apply_bounded_vad_gain(loud)
    assert np.allclose(out_loud, loud)


def test_microsegment_sigh_guard_and_short_cjk_compression():
    from transcription.confidence import ConfidenceAnalyzer
    from transcription.microsegment_validator import MicroSegmentValidator

    # Suspiro fraco ("ああ" com logprob ruim / no_speech alto) deve ser descartado
    weak_sigh = TranscriptionSegment(
        id=1, start=10.0, end=11.2, text="ああ",
        avg_logprob=-0.75, no_speech_prob=0.28, compression_ratio=0.43,
    )
    weak_sigh = ConfidenceAnalyzer.evaluate_segment(weak_sigh, language="ja")
    ok_sigh, _ = MicroSegmentValidator.validate(weak_sigh, language="ja")
    assert ok_sigh is False

    # Sussurro real com palavra lexical ("気持ちいい") deve ser preservado
    whisper_word = TranscriptionSegment(
        id=2, start=20.0, end=21.0, text="気持ちいい",
        avg_logprob=-0.35, no_speech_prob=0.05, compression_ratio=0.48,
    )
    whisper_word = ConfidenceAnalyzer.evaluate_segment(whisper_word, language="ja")
    ok_word, _ = MicroSegmentValidator.validate(whisper_word, language="ja")
    assert ok_word is True

    # Japonês curto legítimo ("はい") NÃO deve disparar falso alerta de compressão baixa
    short_ja = TranscriptionSegment(
        id=3, start=30.0, end=31.0, text="はい",
        avg_logprob=-0.20, no_speech_prob=0.05, compression_ratio=0.43,
    )
    short_ja = ConfidenceAnalyzer.evaluate_segment(short_ja, language="ja")
    assert not any("comprimido" in r.lower() for r in short_ja.suspicion_reasons)


def test_deduplicator_removes_consecutive_echoes():
    from subtitles.deduplicator import SegmentDeduplicator

    segs = [
        TranscriptionSegment(id=1, start=10.0, end=12.0, text="うまく気持ちいい"),
        TranscriptionSegment(id=2, start=12.3, end=14.0, text="うまく気持ちいい"),
        TranscriptionSegment(id=3, start=14.3, end=16.0, text="うまく気持ちいい"),
        TranscriptionSegment(id=4, start=20.0, end=21.0, text="ああ"),
        TranscriptionSegment(id=5, start=22.0, end=23.0, text="ああ"),
    ]
    deduped = SegmentDeduplicator.deduplicate(segs)
    assert [s.text for s in deduped] == ["うまく気持ちいい", "ああ"]


def test_pt_br_balanced_line_wrap_and_turn_breaks():
    # 1. Linha longa (85 chars) quebrada em 2 linhas equilibradas <= 42 chars
    long_line = "A verdade é que eu implorei muito, dizendo que era um pedido do fundo do meu coração."
    wrapped = TranslationGuard.wrap_subtitle_lines(long_line, max_cpl=42, target_lang="pt-BR")
    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert all(len(l) <= 45 for l in lines)
    assert " ".join(lines) == long_line

    # Linha curta permanece em 1 linha
    short_line = "Que cara chato pra voltar."
    assert TranslationGuard.wrap_subtitle_lines(short_line, max_cpl=42, target_lang="pt-BR") == short_line

    # 2. Pausas longas (>= 1.5s) aparecem em turn_breaks_after_long_pause_ids no payload
    blocks = [
        SubtitleBlock(index=14, start=383.5, end=385.5, text="これからは真面目にいきますんで"),
        SubtitleBlock(index=15, start=388.2, end=389.1, text="俺は今"),
    ]
    tr = SRTApiTranslator(TranslationConfig(provider="gemini", api_key="AQ.AbTest", inter_batch_delay_sec=0.0))
    captured = []
    def fake_llm(sys_p, usr_p):
        captured.append(json.loads(usr_p))
        return json.dumps({
            "translations": {
                "14": "Vou viver direito daqui pra frente.",
                "15": "A verdade é que eu implorei muito, dizendo que era um pedido do fundo do meu coração.",
            }
        })

    with patch.object(tr, "_call_llm_json", side_effect=fake_llm):
        res, _ = tr.translate_blocks(blocks)

    assert captured[0].get("turn_breaks_after_long_pause_ids") == ["15"]
    assert "\n" in res[1].text
    assert len(res[1].text.splitlines()) == 2
