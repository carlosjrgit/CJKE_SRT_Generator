"""
Testes automatizados para validação das melhorias de precisão em japonês e ASR v2.
"""

import numpy as np
from unittest.mock import MagicMock, patch

from core.config import FEATURE_FLAGS
from transcription.engine import WhisperEngine, DEFAULT_INITIAL_PROMPTS
from subtitles.models import SubtitleBlock
from subtitles.segmenter import SubtitleSegmenter


def test_default_initial_prompts_configured():
    """Verifica se todas as línguas suportadas possuem prompts orientadores limpos."""
    for lang in ("ja", "zh", "ko", "en"):
        assert lang in DEFAULT_INITIAL_PROMPTS
        assert len(DEFAULT_INITIAL_PROMPTS[lang]) > 5
    assert "「" in DEFAULT_INITIAL_PROMPTS["ja"]
    assert "。" in DEFAULT_INITIAL_PROMPTS["ja"]


def test_whisper_engine_transcribe_arguments():
    """Valida se transcribe_chunk repassa parâmetros limpos de decodificação (sem vazamento de hotwords)."""
    engine = WhisperEngine(model_size_or_path="large-v3-turbo")
    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([], MagicMock())
    engine._model = mock_model

    fake_audio = np.zeros(16000, dtype=np.float32)

    prev_vad = FEATURE_FLAGS.use_silero_vad_segmentation
    try:
        # Testar caminho direto de decodificação com parâmetros seguros
        FEATURE_FLAGS.use_silero_vad_segmentation = False
        engine.transcribe_chunk(fake_audio, language="ja")
        assert mock_model.transcribe.called
        kwargs = mock_model.transcribe.call_args[1]

        assert kwargs["no_repeat_ngram_size"] == 0
        assert kwargs["repetition_penalty"] == 1.0
        assert kwargs["hallucination_silence_threshold"] == 0.8
        assert kwargs["condition_on_previous_text"] is False
        assert kwargs["initial_prompt"] == DEFAULT_INITIAL_PROMPTS["ja"]
        assert "hotwords" not in kwargs  # Sem vazamento de hotwords por padrão!

        # Combinando prompt customizado
        mock_model.reset_mock()
        engine.transcribe_chunk(fake_audio, language="ja", initial_prompt="【固有名詞】")
        kwargs2 = mock_model.transcribe.call_args[1]
        assert "【固有名詞】" in kwargs2["initial_prompt"]
        assert DEFAULT_INITIAL_PROMPTS["ja"] in kwargs2["initial_prompt"]
    finally:
        FEATURE_FLAGS.use_silero_vad_segmentation = prev_vad


def test_audio_extractor_clean_highpass_without_dynaudnorm():
    """Verifica se o FFmpeg entrega áudio cru limpo (apenas highpass=80Hz, sem dynaudnorm destrutivo)."""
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
        af_val = cmd[cmd.index("-af") + 1]
        assert "highpass=f=80" in af_val
        assert "dynaudnorm" not in af_val


def test_orphan_fragment_stitching():
    """Garante que microfragmentos sem pontuação sejam costurados ao bloco anterior."""
    segmenter = SubtitleSegmenter(language_code="ja")

    block1 = SubtitleBlock(index=1, start=1.0, end=3.0, text="私は日本語を勉強しています")
    block2 = SubtitleBlock(index=2, start=3.1, end=3.4, text="今も")

    stitched = segmenter._stitch_short_blocks([block1, block2])
    assert len(stitched) == 1
    assert "今も" in stitched[0].text
    assert stitched[0].end == 3.4
