"""
Módulo SpeechGate: Portão de decisão para diferenciar atividade vocal não-léxica
(gemidos, respirações ofegantes, zumbidos mecânicos) de fala linguística real,
preservando sussurros e fusões de respiração/gemido com palavras articuladas.
"""

import logging
import re
import numpy as np

from core.config import FEATURE_FLAGS
from subtitles.models import TranscriptionSegment
from japanese.jav_profile import (
    PURE_NON_LEXICAL_JA_PATTERNS,
    is_pure_non_lexical_vocalization,
    contains_real_lexical_content,
)

logger = logging.getLogger(__name__)


class GateDecision:
    SPEECH = "SPEECH"
    NON_SPEECH = "NON_SPEECH"
    UNCERTAIN = "UNCERTAIN"


# Compatibilidade retroativa: padrões de vocalizações humanas não-léxicas puras
NON_LEXICAL_VOCALIZATION_PATTERNS = PURE_NON_LEXICAL_JA_PATTERNS


class SpeechGate:
    """
    Avalia a probabilidade de um segmento conter fala linguística legítima.
    Classifica como SPEECH, UNCERTAIN ou NON_SPEECH com base em evidência combinada
    (energia relativa ao piso de ruído, análise espectral de formantes/sussurro/respiração/zumbido,
    confiança estatística e conteúdo léxico), sem jamais descartar falas baixas por um único
    limiar arbitrário de RMS.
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

        is_jav = getattr(FEATURE_FLAGS, "is_jav_profile", False)

        # 1. Checagem de energia acústica RMS relativa
        local_rms = 0.0
        if audio_slice is not None and len(audio_slice) > 0:
            local_rms = float(np.sqrt(np.mean(audio_slice**2)))
            segment.acoustic_score = local_rms

        # Definir piso de ruído de referência
        floor_ref = noise_floor_rms if (noise_floor_rms is not None and noise_floor_rms > 0) else 0.001

        # 1b. Análise Espectral avançada (Formantes, Sussurros, Respiração Turbulenta e Zumbido Mecânico)
        has_spectral_speech = False
        is_mechanical_hum = False
        is_breath_noise = False
        if getattr(FEATURE_FLAGS, "use_spectral_analysis", False) and audio_slice is not None and len(audio_slice) > 64:
            from media.spectral_analyzer import SpectralAnalyzer
            spectral_profile = SpectralAnalyzer.analyze_slice(audio_slice, sample_rate=sample_rate)
            has_spectral_speech = spectral_profile.has_voice_formants or spectral_profile.has_whisper_signature
            is_mechanical_hum = spectral_profile.has_mechanical_hum
            is_breath_noise = spectral_profile.is_likely_breath_noise

        # 2. Descarte de vocalizações puramente não-léxicas (gemidos, respirações, suspiros SEM palavras)
        # IMPORTANTE: Avaliar ANTES do atalho de formantes espectrais, pois gemidos humanos reais
        # possuem formantes vocais (300–3400Hz). Se houver qualquer palavra real fundida com o gemido
        # (ex: "あっ、ダメ…", "はぁ…気持ちいい"), is_pure_non_lexical_vocalization retorna False e é PRESERVADO.
        if not FEATURE_FLAGS.include_non_lexical_vocalizations and is_pure_non_lexical_vocalization(text):
            if segment.confidence_score < 0.88 or segment.no_speech_prob > 0.25 or segment.duration < 1.2:
                logger.info(f"[SPEECH GATE] Vocalização pura não-léxica descartada: '{text}'")
                return GateDecision.NON_SPEECH
            return GateDecision.UNCERTAIN

        # 2b. Zumbido mecânico puro (vibrador/motor) ou respiração turbulenta pura sem fala confiável
        if (is_mechanical_hum or is_breath_noise) and (
            segment.no_speech_prob > 0.45 or segment.avg_logprob < -0.95
        ):
            if not contains_real_lexical_content(text) or segment.confidence_score < 0.45:
                reason_tag = "zumbido mecânico" if is_mechanical_hum else "ruído turbulento de respiração"
                logger.info(
                    f"[SPEECH GATE] Evidência espectral de {reason_tag} sem fala confiável "
                    f"(no_speech={segment.no_speech_prob:.2f}, logprob={segment.avg_logprob:.2f}) -> NON_SPEECH: '{text}'"
                )
                return GateDecision.NON_SPEECH

        # 2c. Se o analisador espectral detectou assinatura física de voz humana ou sussurro
        # E o texto possui conteúdo léxico (não é gemido puro), nunca descartar como NON_SPEECH!
        if has_spectral_speech:
            logprob_floor = -1.05 if is_jav else -0.90
            if segment.avg_logprob > logprob_floor:
                return GateDecision.SPEECH
            return GateDecision.UNCERTAIN

        # 3. Evidência estatística forte combinada para NON_SPEECH
        # Nunca descarta apenas por RMS baixo! Exige que o Whisper também aponte ausência de fala e logprob ruim.
        is_acoustically_silent = (audio_slice is not None and len(audio_slice) > 0 and local_rms < (floor_ref * 0.8))

        if is_acoustically_silent and segment.no_speech_prob > 0.60 and segment.avg_logprob < -1.0:
            logger.info(
                f"[SPEECH GATE] Evidência forte de ausência de fala (RMS={local_rms:.5f}, "
                f"no_speech={segment.no_speech_prob:.2f}, logprob={segment.avg_logprob:.2f}) -> NON_SPEECH"
            )
            return GateDecision.NON_SPEECH

        no_speech_cut = 0.78 if is_jav else 0.70
        logprob_cut = -1.20 if is_jav else -1.10
        if segment.no_speech_prob > no_speech_cut and segment.avg_logprob < logprob_cut:
            logger.info(
                f"[SPEECH GATE] Alta probabilidade estatística de ruído/silêncio (no_speech={segment.no_speech_prob:.2f}, "
                f"logprob={segment.avg_logprob:.2f}) -> NON_SPEECH"
            )
            return GateDecision.NON_SPEECH

        # 4. Evidência positiva de fala clara
        if segment.no_speech_prob < 0.28 and segment.avg_logprob > -0.60:
            return GateDecision.SPEECH

        # 5. Se o RMS for audível em relação ao piso e logprob for aceitável
        if audio_slice is not None and len(audio_slice) > 0 and local_rms > (floor_ref * 1.4) and segment.avg_logprob > -0.85:
            return GateDecision.SPEECH

        # Em caso de dúvida, manter como UNCERTAIN para que possa passar por retry e validações
        return GateDecision.UNCERTAIN
