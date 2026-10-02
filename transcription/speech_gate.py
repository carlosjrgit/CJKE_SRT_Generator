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
    Avalia a probabilidade de um segmento conter fala linguística legítima.
    Classifica como SPEECH, UNCERTAIN ou NON_SPEECH com base em evidência combinada
    (energia relativa ao piso de ruído, confiança estatística e morfologia),
    sem jamais descartar falas baixas por um único limiar arbitrário de RMS.
    """

    @classmethod
    def evaluate(
        cls,
        segment: TranscriptionSegment,
        audio_slice: np.ndarray | None = None,
        sample_rate: int = 16000,
        noise_floor_rms: float | None = None,
    ) -> str:
        """
        Retorna GateDecision: SPEECH, UNCERTAIN ou NON_SPEECH.
        NON_SPEECH definitivo exige evidência forte combinada.
        """
        text = segment.final_text.strip()
        if not text:
            return GateDecision.NON_SPEECH

        # 1. Checagem de energia acústica RMS relativa
        local_rms = 0.0
        if audio_slice is not None and len(audio_slice) > 0:
            local_rms = float(np.sqrt(np.mean(audio_slice**2)))
            segment.acoustic_score = local_rms

        # Definir piso de ruído de referência
        floor_ref = noise_floor_rms if (noise_floor_rms is not None and noise_floor_rms > 0) else 0.001

        # 1b. Análise Espectral avançada de Formantes Vocais e Sussurros
        has_spectral_speech = False
        spectral_profile = None
        if getattr(FEATURE_FLAGS, "use_spectral_analysis", False) and audio_slice is not None and len(audio_slice) > 64:
            from media.spectral_analyzer import SpectralAnalyzer
            spectral_profile = SpectralAnalyzer.analyze_slice(audio_slice, sample_rate=sample_rate)
            has_spectral_speech = spectral_profile.has_voice_formants or spectral_profile.has_whisper_signature

        # 2. Descarte de vocalizações puramente não-léxicas (gemidos, respirações, suspiros sem palavras)
        # Se houver qualquer palavra real misturada ou se a flag permitir, preservar!
        if not FEATURE_FLAGS.include_non_lexical_vocalizations and not has_spectral_speech:
            for pat in NON_LEXICAL_VOCALIZATION_PATTERNS:
                if re.match(pat, text):
                    # Se for puramente ruído vocal sem qualquer palavra léxica real
                    # E apresentar baixa evidência de fala estruturada
                    if segment.confidence_score < 0.85 or segment.no_speech_prob > 0.30 or segment.duration < 1.0:
                        logger.info(f"[SPEECH GATE] Vocalização pura não-léxica descartada: '{text}'")
                        return GateDecision.NON_SPEECH
                    else:
                        # Dúvida razoável: manter como UNCERTAIN para reavaliação
                        return GateDecision.UNCERTAIN

        # Se o analisador espectral detectou assinatura física de voz humana ou sussurro,
        # jamais descartar como NON_SPEECH, mesmo que o volume RMS seja baixo!
        if has_spectral_speech:
            if segment.avg_logprob > -0.90:
                return GateDecision.SPEECH
            return GateDecision.UNCERTAIN

        # 3. Evidência estatística forte combinada para NON_SPEECH
        # Nunca descarta apenas por RMS baixo! Exige que o Whisper também aponte ausência de fala e logprob ruim
        is_acoustically_silent = (audio_slice is not None and len(audio_slice) > 0 and local_rms < (floor_ref * 0.8))
        
        if is_acoustically_silent and segment.no_speech_prob > 0.60 and segment.avg_logprob < -1.0:
            logger.info(
                f"[SPEECH GATE] Evidência forte de ausência de fala (RMS={local_rms:.5f}, "
                f"no_speech={segment.no_speech_prob:.2f}, logprob={segment.avg_logprob:.2f}) -> NON_SPEECH"
            )
            return GateDecision.NON_SPEECH

        if segment.no_speech_prob > 0.70 and segment.avg_logprob < -1.10:
            logger.info(
                f"[SPEECH GATE] Alta probabilidade estatística de ruído/silêncio (no_speech={segment.no_speech_prob:.2f}, "
                f"logprob={segment.avg_logprob:.2f}) -> NON_SPEECH"
            )
            return GateDecision.NON_SPEECH

        # 4. Evidência positiva de fala clara
        if segment.no_speech_prob < 0.25 and segment.avg_logprob > -0.55:
            return GateDecision.SPEECH

        # 5. Se o RMS for audível em relação ao piso e logprob for aceitável
        if audio_slice is not None and len(audio_slice) > 0 and local_rms > (floor_ref * 1.5) and segment.avg_logprob > -0.80:
            return GateDecision.SPEECH

        # Em caso de dúvida, manter como UNCERTAIN para que possa passar por retry e validações
        return GateDecision.UNCERTAIN
