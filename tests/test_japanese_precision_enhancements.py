"""
Testes automatizados para validação das melhorias de precisão em japonês e ASR.
Inspirados nas técnicas de engenharia reversa do VoiceStudio e Whisper.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from transcription.engine import WhisperEngine, DEFAULT_INITIAL_PROMPTS
from subtitles.models import TranscriptionSegment, SubtitleBlock, WordTiming
from subtitles.segmenter import SubtitleSegmenter


def test_default_initial_prompts_configured():
    """Verifica se todas as línguas suportadas possuem prompts orientadores estratégicos."""
    for lang in ("ja", "zh", "ko", "en"):
        assert lang in DEFAULT_INITIAL_PROMPTS
        assert len(DEFAULT_INITIAL_PROMPTS[lang]) > 5
    # Japonês deve conter pontuação formal
    assert "「" in DEFAULT_INITIAL_PROMPTS["ja"]
    assert "。" in DEFAULT_INITIAL_PROMPTS["ja"]


def test_whisper_engine_transcribe_arguments():
    """Valida se transcribe_chunk repassa os parâmetros seguros de decodificação anti-mutilação."""
    engine = WhisperEngine()
    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([], MagicMock())
    engine._model = mock_model

    fake_audio = np.zeros(16000, dtype=np.float32)

    # 1. Teste para Japonês sem prompt customizado
    engine.transcribe_chunk(fake_audio, language="ja")
    assert mock_model.transcribe.called
    kwargs = mock_model.transcribe.call_args[1]

    assert kwargs["no_repeat_ngram_size"] == 0, "no_repeat_ngram_size DEVE ser 0 para não bloquear reduplicações em japonês"
    assert kwargs["repetition_penalty"] == 1.0, "repetition_penalty DEVE ser 1.0 para manter neutralidade morfológica"
    assert kwargs["hallucination_silence_threshold"] == 0.8
    assert kwargs["initial_prompt"] == DEFAULT_INITIAL_PROMPTS["ja"]
    assert kwargs["temperature"] == [0.0, 0.2, 0.4, 0.6, 0.8]

    # 2. Teste combinando prompt customizado
    mock_model.reset_mock()
    engine.transcribe_chunk(fake_audio, language="ja", initial_prompt="【アニメ・固有名詞】")
    kwargs2 = mock_model.transcribe.call_args[1]
    assert "【アニメ・固有名詞】" in kwargs2["initial_prompt"]
    assert DEFAULT_INITIAL_PROMPTS["ja"] in kwargs2["initial_prompt"]


def test_audio_extractor_highpass_filter():
    """Verifica se o comando FFmpeg inclui o filtro passa-altas de 80Hz para remoção de rumble."""
    from media.audio_extractor import AudioExtractor

    with patch("subprocess.Popen") as mock_popen:
        mock_proc = MagicMock()
        mock_proc.communicate.return_value = (b"", b"")
        mock_proc.returncode = 0
        mock_popen.return_value = mock_proc

        AudioExtractor.extract_chunk_to_numpy("dummy_video.mkv", start_sec=0.0, end_sec=5.0)

        assert mock_popen.called
        cmd = mock_popen.call_args[0][0]
        assert "-af" in cmd
        af_idx = cmd.index("-af")
        assert "highpass=f=80" in cmd[af_idx + 1]


def test_orphan_fragment_stitching():
    """Garante que microfragmentos sem pontuação sejam costurados ao bloco anterior."""
    segmenter = SubtitleSegmenter(language_code="ja")

    block1 = SubtitleBlock(index=1, start=1.0, end=3.0, text="私は日本語を勉強しています")
    # Fragmento órfão muito curto (0.3s) e sem pontuação forte, muito próximo (gap 0.1s)
    block2 = SubtitleBlock(index=2, start=3.1, end=3.4, text="今も")

    stitched = segmenter._stitch_short_blocks([block1, block2])
    assert len(stitched) == 1
    assert "今も" in stitched[0].text
    assert stitched[0].end == 3.4
