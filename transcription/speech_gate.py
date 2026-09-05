"""
Módulo SpeechGate: Portão de decisão para diferenciar atividade vocal não-léxica de fala linguística real.
"""

from typing import Sequence
import logging
import re
import numpy as np

from core.config import FEATURE_FLAGS
from subtitles.models import TranscriptionSegment, RejectionReason

logger = logging.getLogger(__name__)


class GateDecision:
    SPEECH = "SPEECH"
    NON_SPEECH = "NON_SPEECH"
    UNCERTAIN = "UNCERTAIN"


# Padrões de vocalizações humanas não-léxicas puras (gemidos, suspiros, respirações e interjeições vazias)
NON_LEXICAL_VOCALIZATION_PATTERNS = [
    r"^[あぁアァいぃイィうぅウゥえぇエェおぉオォんンー〜~\.\,\s\!]+$",
    r"^[はハふフへヘほホ][ぁ-んァ-ヶー〜~\.\,\s\!]*$",  # suspiros, risinhos tipo はぁ, ふぅ
    r"^[うウ][っッ]?[くグぐ][ぅー〜~\.\,\s\!]*$",        # gemidos tipo うぐぅ, うっ
]


class SpeechGate:
    """
    Avalia a probabilidade de um segmento conter fala linguística legítima antes de permitir
    que ele prossiga para retranscrições ou revisão contextual.
    """

    @classmethod
    def evaluate(
        cls,
        segment: TranscriptionSegment,
        audio_slice: np.ndarray | None = None,
        sample_rate: int = 16000
    ) -> str:
        """
        Retorna GateDecision: SPEECH, NON_SPEECH ou UNCERTAIN.
        """
        text = segment.text.strip()
        if not text:
            return GateDecision.NON_SPEECH

        # 1. Checagem de energia acústica RMS se o áudio estiver disponível
        if audio_slice is not None and len(audio_slice) > 0:
            rms = float(np.sqrt(np.mean(audio_slice**2)))
            if rms < 0.002:
                logger.debug(f"[SPEECH GATE] Energia RMS quase nula ({rms:.5f}) -> NON_SPEECH")
                return GateDecision.NON_SPEECH

        # 2. Descarte de vocalizações não-léxicas (gemidos, respirações, suspiros)
        if not FEATURE_FLAGS.include_non_lexical_vocalizations:
            for pat in NON_LEXICAL_VOCALIZATION_PATTERNS:
                if re.match(pat, text):
                    # Se for apenas som vocal sem morfemas de fala e tiver duração curta ou confiança não-perfeita
                    if segment.confidence_score < 0.90 or segment.no_speech_prob > 0.15 or segment.duration < 1.5:
                        logger.info(f"[SPEECH GATE] Vocalização não-léxica descartada: '{text}'")
                        return GateDecision.NON_SPEECH

        # 3. Combinação de no_speech_prob e avg_logprob do Whisper
        if segment.no_speech_prob > 0.45 and segment.avg_logprob < -0.75:
            logger.info(
                f"[SPEECH GATE] Alta probabilidade de silêncio (no_speech={segment.no_speech_prob:.2f}, "
                f"logprob={segment.avg_logprob:.2f}) -> NON_SPEECH"
            )
            return GateDecision.NON_SPEECH

        if segment.no_speech_prob < 0.20 and segment.avg_logprob > -0.50:
            return GateDecision.SPEECH

        # Casos de dúvida razoável
        return GateDecision.UNCERTAIN
