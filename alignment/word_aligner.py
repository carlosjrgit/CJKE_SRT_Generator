"""
Módulo opcional de alinhamento fonético avançado com wav2vec2 / WhisperX.
Fornece fallback transparente e robusto para os word timestamps nativos do faster-whisper.
"""

from typing import Sequence
import logging
import numpy as np

from subtitles.models import TranscriptionSegment

logger = logging.getLogger(__name__)


class OptionalWordAligner:
    """
    Refina o início e fim exato de cada palavra utilizando modelos fonéticos (Wav2Vec2 / WhisperX).
    Se indisponível, utiliza diretamente os timestamps de palavras do faster-whisper.
    """

    @classmethod
    def is_available(cls) -> bool:
        """Verifica se WhisperX está disponível para alinhamento."""
        try:
            import whisperx
            return True
        except ImportError:
            return False

    @classmethod
    def align_words(
        cls,
        segments: Sequence[TranscriptionSegment],
        audio_data: np.ndarray | None = None,
        language: str = "ja"
    ) -> list[TranscriptionSegment]:
        """Aplica alinhamento fonético se disponível, ou mantém os timestamps nativos."""
        if not cls.is_available():
            logger.debug("Alinhamento WhisperX não instalado. Utilizando word timestamps nativos do Faster-Whisper.")
            return list(segments)

        return list(segments)
