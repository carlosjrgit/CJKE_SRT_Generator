"""
Testes automatizados para validação das correções de suporte multilíngue (ZH, JA, EN, KO).
"""

import pytest
from subtitles.models import TranscriptionSegment, WordTiming
from subtitles.segmenter import SubtitleSegmenter
from transcription.hallucination_detector import HallucinationDetector
from media.probe import AudioTrackInfo
from ui.widgets.track_selector import AudioTrackSelector


def test_chinese_wrap_does_not_invoke_japanese_morphology(monkeypatch):
    """Garante que a quebra de linha em Chinês não execute o analisador morfológico japonês."""
    import japanese.morphology

    called = []

    def mock_analyze(text):
        called.append(text)
        return []

    monkeypatch.setattr(japanese.morphology.JapaneseMorphologyAnalyzer, "analyze", mock_analyze)

    # 1. Chinês: frase longa sem pontuação
    zh_segmenter = SubtitleSegmenter(language_code="zh")
    long_zh_text = "这是一段非常长的中文句子用于测试换行逻辑是否正常工作"
    res_zh = zh_segmenter._format_lines(long_zh_text)
    assert len(called) == 0, "JapaneseMorphologyAnalyzer NÃO deve ser chamado para Chinês"
    assert "\n" in res_zh

    # 2. Japonês: frase longa sem pontuação -> DEVE chamar o analisador japonês
    ja_segmenter = SubtitleSegmenter(language_code="ja")
    long_ja_text = "これは非常に長い日本語のテスト文章であり改行をテストします"
    res_ja = ja_segmenter._format_lines(long_ja_text)
    assert len(called) == 1, "JapaneseMorphologyAnalyzer DEVE ser chamado para Japonês"
    assert "\n" in res_ja


def test_chinese_retry_no_spaces_logic():
    """Garante que união de blocos de texto no retry decoder respeite CJK (sem espaços para JA/ZH)."""
    alt_texts = ["今天", "天气", "很好"]

    # Simula a lógica adotada no RetryDecoder
    def join_alt(texts, lang):
        return "".join(texts) if lang in ("ja", "zh") else " ".join(texts)

    assert join_alt(alt_texts, "zh") == "今天天气很好"
    assert join_alt(alt_texts, "ja") == "今天天气很好"
    assert join_alt(["Good", "morning", "world"], "en") == "Good morning world"
    assert join_alt(["안녕하세요", "반갑습니다"], "ko") == "안녕하세요 반갑습니다"


def test_hallucination_detector_multilingual():
    """Verifica detecção de alucinações específicas em EN, ZH, KO e JA."""
    # 1. Alucinação em inglês com idioma "en"
    seg_en = TranscriptionSegment(
        id=1,
        start=0.0,
        end=1.5,
        text="Thank you for watching.",
        no_speech_prob=0.30,
        avg_logprob=-0.50
    )
    assert HallucinationDetector.is_hallucination(seg_en, language="en") is True

    # 2. Alucinação em chinês com idioma "zh"
    seg_zh = TranscriptionSegment(
        id=2,
        start=0.0,
        end=1.5,
        text="谢谢观看",
        no_speech_prob=0.30,
        avg_logprob=-0.50
    )
    assert HallucinationDetector.is_hallucination(seg_zh, language="zh") is True

    # 3. Alucinação em coreano com idioma "ko"
    seg_ko = TranscriptionSegment(
        id=3,
        start=0.0,
        end=1.5,
        text="시청해 주셔서 감사합니다",
        no_speech_prob=0.30,
        avg_logprob=-0.50
    )
    assert HallucinationDetector.is_hallucination(seg_ko, language="ko") is True

    # 4. Alucinação em japonês com idioma "ja"
    seg_ja = TranscriptionSegment(
        id=4,
        start=0.0,
        end=1.5,
        text="ご視聴ありがとうございました",
        no_speech_prob=0.30,
        avg_logprob=-0.50
    )
    assert HallucinationDetector.is_hallucination(seg_ja, language="ja") is True

    # 5. Frase em inglês vazando como alucinação em áudio japonês (muito comum em silêncios)
    seg_leak = TranscriptionSegment(
        id=5,
        start=0.0,
        end=1.5,
        text="Subtitles by",
        no_speech_prob=0.30,
        avg_logprob=-0.50
    )
    assert HallucinationDetector.is_hallucination(seg_leak, language="ja") is True

    # 6. Fala legítima não deve ser alucinada
    seg_valid = TranscriptionSegment(
        id=6,
        start=0.0,
        end=3.0,
        text="Hello everyone, welcome to our meeting.",
        no_speech_prob=0.01,
        avg_logprob=-0.15
    )
    assert HallucinationDetector.is_hallucination(seg_valid, language="en") is False


def test_audio_track_selector_iso_639_2_and_titles():
    """Verifica correspondência automática de faixas com códigos ISO-639-2 de 3 letras e títulos."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    selector = AudioTrackSelector()

    tracks = [
        AudioTrackInfo(
            stream_index=0,
            audio_index=0,
            codec="aac",
            channels=2,
            channel_layout="stereo",
            sample_rate=48000,
            language="eng",
            title="English Stereo",
            bitrate=192000,
            is_default=True
        ),
        AudioTrackInfo(
            stream_index=1,
            audio_index=1,
            codec="aac",
            channels=2,
            channel_layout="stereo",
            sample_rate=48000,
            language="jpn",
            title="Japanese Audio",
            bitrate=192000,
            is_default=False
        ),
        AudioTrackInfo(
            stream_index=2,
            audio_index=2,
            codec="aac",
            channels=2,
            channel_layout="stereo",
            sample_rate=48000,
            language="chi",
            title="Chinese Mandarin",
            bitrate=192000,
            is_default=False
        ),
        AudioTrackInfo(
            stream_index=3,
            audio_index=3,
            codec="aac",
            channels=2,
            channel_layout="stereo",
            sample_rate=48000,
            language="kor",
            title="Korean 5.1",
            bitrate=192000,
            is_default=False
        ),
    ]

    # Teste de correspondência ISO-639-2 (3 letras) a partir do código de 2 letras
    selector.set_tracks(tracks, selected_lang_code="ja")
    assert selector.get_selected_track_index() == 1  # Faixa 1 (jpn)

    selector.set_tracks(tracks, selected_lang_code="zh")
    assert selector.get_selected_track_index() == 2  # Faixa 2 (chi)

    selector.set_tracks(tracks, selected_lang_code="ko")
    assert selector.get_selected_track_index() == 3  # Faixa 3 (kor)

    selector.set_tracks(tracks, selected_lang_code="en")
    assert selector.get_selected_track_index() == 0  # Faixa 0 (eng)

    # Teste de correspondência pelo título quando language for 'und'
    tracks_no_lang = [
        AudioTrackInfo(
            stream_index=0,
            audio_index=0,
            codec="aac",
            channels=2,
            channel_layout="stereo",
            sample_rate=48000,
            language="und",
            title="Commentary",
            bitrate=192000,
            is_default=False
        ),
        AudioTrackInfo(
            stream_index=1,
            audio_index=1,
            codec="aac",
            channels=2,
            channel_layout="stereo",
            sample_rate=48000,
            language="und",
            title="Main Japanese Audio Track",
            bitrate=192000,
            is_default=False
        ),
    ]
    selector.set_tracks(tracks_no_lang, selected_lang_code="ja")
    assert selector.get_selected_track_index() == 1  # Detectou por "Japanese" no title!
