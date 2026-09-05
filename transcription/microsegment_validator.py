"""
Validador de microsegmentos e taxa de caracteres por segundo.
Impede que ruídos de frações de segundo sejam interpretados como frases longas.
"""

import logging
from core.config import FEATURE_FLAGS
from subtitles.models import TranscriptionSegment, RejectionReason

logger = logging.getLogger(__name__)


class MicroSegmentValidator:
    """
    Verifica a plausibilidade física da relação entre a duração temporal do áudio
    e a quantidade de texto gerado pelo ASR.
    """

    @classmethod
    def validate(cls, segment: TranscriptionSegment) -> tuple[bool, str | None]:
        """
        Retorna (is_valid, rejection_reason). Se inválido, indica o motivo do descarte.
        """
        duration = segment.duration
        clean_text = segment.text.strip()

        if not clean_text:
            return False, RejectionReason.NON_SPEECH

        # 1. Duração microscópica nula ou sub-atômica (< 50ms)
        if duration <= 0.05:
            return False, RejectionReason.MICRO_SEGMENT

        # 2. Taxa de caracteres por segundo fisicamente impossível
        chars_per_sec = len(clean_text) / duration
        if chars_per_sec > FEATURE_FLAGS.max_chars_per_sec and duration < 0.80:
            logger.warning(
                f"[GUARD REJEIÇÃO] Taxa de texto impossível detectada: {len(clean_text)} chars em {duration:.2f}s "
                f"({chars_per_sec:.1f} chars/s > limite {FEATURE_FLAGS.max_chars_per_sec}): '{clean_text}'"
            )
            return False, RejectionReason.IMPOSSIBLE_TEXT_RATE

        # 3. Microsegmentos (< 350ms) com baixa confiança acústica ou suspeita
        if duration < FEATURE_FLAGS.min_valid_segment_duration:
            if segment.confidence_score < 0.65 or segment.no_speech_prob > 0.35 or len(clean_text) > 8:
                logger.warning(
                    f"[GUARD REJEIÇÃO] Microsegmento instável descartado ({duration:.2f}s, Confiança: {segment.confidence_score:.2f}): '{clean_text}'"
                )
                return False, RejectionReason.MICRO_SEGMENT

        # 4. Alta taxa de compressão associada a baixa confiança
        if segment.compression_ratio > 2.6 and segment.confidence_score < 0.70:
            logger.warning(
                f"[GUARD REJEIÇÃO] Segmento com taxa de compressão anômala ({segment.compression_ratio:.2f}): '{clean_text}'"
            )
            return False, RejectionReason.HIGH_COMPRESSION_RATIO

        return True, None
