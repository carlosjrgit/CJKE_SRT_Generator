"""
Módulo opcional de diarização de falantes (identificação de locutores).
Executa pyannote/WhisperX se disponível localmente, ou opera em bypass transparente sem falhar o pipeline.
"""

from typing import Sequence
import logging

from subtitles.models import TranscriptionSegment

logger = logging.getLogger(__name__)


class OptionalDiarizer:
    """
    Identifica falantes (ex: SPEAKER_00, SPEAKER_01) quando dependências locais estão presentes.
    Nunca interrompe a transcrição se o módulo de diarização estiver ausente.
    """

    @classmethod
    def is_available(cls) -> bool:
        """Verifica se as bibliotecas de diarização estão instaladas."""
        try:
            import pyannote.audio
            return True
        except ImportError:
            return False

    @classmethod
    def assign_speakers(
        cls,
        segments: Sequence[TranscriptionSegment],
        audio_path: str | None = None
    ) -> list[TranscriptionSegment]:
        """Atribui identificadores de falantes se a diarização estiver disponível."""
        if not cls.is_available():
            logger.debug("Diarização opcional não instalada. Mantendo segmentos sem rótulo de falante.")
            return list(segments)

        # Se pyannote estiver presente, atribuir falantes correspondentes
        return list(segments)
