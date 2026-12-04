"""
Analisador de confiança multi-métrica para segmentos de transcrição do Whisper.
Calcula scores compostos e classifica a integridade acústico-estatística de cada fala.
"""

from typing import Sequence
import logging
import math
import re

from subtitles.models import TranscriptionSegment, ConfidenceLevel

logger = logging.getLogger(__name__)


class ConfidenceAnalyzer:
    """
    Avalia a probabilidade de acerto e detecta segmentos com potencial de erro do ASR
    combinando logprob, no_speech_prob, word probabilities e anomalias textuais.
    """

    # Limiares de classificação de confiança
    HIGH_THRESHOLD = 0.82
    MEDIUM_THRESHOLD = 0.60
    LOW_THRESHOLD = 0.38

    @classmethod
    def evaluate_segment(
        cls,
        segment: TranscriptionSegment,
        language: str = "ja"
    ) -> TranscriptionSegment:
        """
        Analisa o segmento, atribui confidence_score [0.0 - 1.0], classifica o nível de confiança
        e lista eventuais razões de suspeita.
        """
        reasons: list[str] = []
        scores: list[float] = []
        weights: list[float] = []

        from core.config import FEATURE_FLAGS
        is_jav = (language == "ja" and getattr(FEATURE_FLAGS, "is_jav_profile", False))

        # Calibração de pesos por perfil:
        # No perfil JAV, respiração/sussurros/zumbidos elevam no_speech_prob mesmo em fala real,
        # enquanto a probabilidade por palavra (word_probs) é o indicador mais fiel de fala articulada.
        w_logprob = 0.33 if is_jav else 0.35
        w_no_speech = 0.12 if is_jav else 0.20
        w_words = 0.40 if is_jav else 0.30
        w_comp = 0.15

        # 1. Métrica: avg_logprob (Normalizado de -2.5..0 para 0.0..1.0)
        logprob = segment.avg_logprob
        logprob_score = max(0.0, min(1.0, math.exp(logprob))) if logprob <= 0 else 1.0
        scores.append(logprob_score)
        weights.append(w_logprob)

        low_logprob_cut = -1.08 if is_jav else -0.90
        mod_logprob_cut = -0.78 if is_jav else -0.65
        if logprob < low_logprob_cut:
            reasons.append(f"avg_logprob muito baixo ({logprob:.2f})")
        elif logprob < mod_logprob_cut:
            reasons.append(f"avg_logprob moderado ({logprob:.2f})")

        # 2. Métrica: no_speech_prob (penalização se o modelo achar que é silêncio)
        no_speech = segment.no_speech_prob
        no_speech_score = max(0.0, 1.0 - no_speech)
        scores.append(no_speech_score)
        weights.append(w_no_speech)

        no_speech_warn = 0.55 if is_jav else 0.45
        if no_speech > no_speech_warn:
            reasons.append(f"Alta probabilidade de ausência de fala ({no_speech:.2f})")

        # 3. Métrica: Probabilidade por Palavra (Word Timings)
        if segment.words:
            word_probs = [max(0.0, min(1.0, w.probability)) for w in segment.words]
            mean_word_prob = sum(word_probs) / len(word_probs)
            min_word_prob = min(word_probs)
            low_prob_words = sum(1 for p in word_probs if p < 0.45)
            low_prob_ratio = low_prob_words / len(word_probs)

            # Score de palavras ponderando média e mínimo
            word_metric_score = (mean_word_prob * 0.72) + (min_word_prob * 0.28)
            scores.append(word_metric_score)
            weights.append(w_words)

            if low_prob_ratio >= 0.40:
                reasons.append(f"{low_prob_words}/{len(word_probs)} palavras com confiança < 0.45")
            if min_word_prob < 0.20:
                reasons.append(f"Palavra com probabilidade crítica ({min_word_prob:.2f})")
        else:
            scores.append(logprob_score)
            weights.append(w_words)

        # 4. Métrica: Compression Ratio (indica repetição ou compressão anômala)
        # No perfil JAV, repetições enfáticas curtas ("ダメダメダメ") elevam levemente o compression_ratio.
        # Textos CJK muito curtos (<= 6 chars, ex: "はい", "うん", "わかった") naturalmente têm
        # compression_ratio ~0.40–0.55 no gzip e não devem ser penalizados como anômalos.
        comp_ratio = segment.compression_ratio
        comp_upper = 2.65 if is_jav else 2.4
        flat_len = len(re.sub(r"\s+", "", segment.text or ""))
        if comp_ratio > comp_upper:
            scores.append(0.20)
            weights.append(w_comp)
            reasons.append(f"Compression ratio anômalo ({comp_ratio:.2f})")
        elif comp_ratio < 0.60 and not (language in ("ja", "zh", "ko") and flat_len <= 6):
            scores.append(0.40)
            weights.append(w_comp)
            reasons.append(f"Texto excessivamente comprimido ({comp_ratio:.2f})")
        else:
            scores.append(1.0)
            weights.append(w_comp)

        # 5. Penalidades linguísticas específicas (Japonês)
        if language == "ja":
            text = segment.text.strip()
            # Letras latinas isoladas ou símbolos estranhos no japonês
            latin_noise = re.findall(r"[a-zA-Z]{1,2}(?=[^a-zA-Z]|$)", text)
            if latin_noise and len(text) > 0 and (len("".join(latin_noise)) / len(text)) > 0.25:
                scores.append(0.30)
                weights.append(0.10)
                reasons.append("Presença excessiva de caracteres latinos avulsos no japonês")

            # Hiragana isolado ou pontuação desconexa (ex: "っ", "ー", "、")
            if len(text) <= 2 and text in ("っ", "ッ", "ー", "、", "。", "ん", "ン"):
                scores.append(0.10)
                weights.append(0.20)
                reasons.append("Token fonético fragmentado e isolado")

        # Cálculo do Score Composto
        total_weight = sum(weights)
        composite_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
        composite_score = max(0.0, min(1.0, composite_score))

        # Atribuição de Nível
        if composite_score >= cls.HIGH_THRESHOLD and not reasons:
            level = ConfidenceLevel.HIGH
            is_suspicious = False
        elif composite_score >= cls.MEDIUM_THRESHOLD:
            level = ConfidenceLevel.MEDIUM
            is_suspicious = len(reasons) > 0
        elif composite_score >= cls.LOW_THRESHOLD:
            level = ConfidenceLevel.LOW
            is_suspicious = True
        else:
            level = ConfidenceLevel.VERY_LOW
            is_suspicious = True

        segment.confidence_score = round(composite_score, 3)
        segment.confidence_level = level
        segment.is_suspicious = is_suspicious
        segment.suspicion_reasons = reasons

        return segment

    @classmethod
    def evaluate_all(
        cls,
        segments: Sequence[TranscriptionSegment],
        language: str = "ja"
    ) -> list[TranscriptionSegment]:
        """Avalia uma sequência de segmentos."""
        return [cls.evaluate_segment(s, language=language) for s in segments]
