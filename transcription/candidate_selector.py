"""
Seletor rigoroso de candidatos a transcrição baseado em prioridade acústica e integridade morfológica.
Garante que hipóteses acústicas superiores nunca sejam substituídas por hipóteses textuais inferiores.
"""

from typing import Sequence
import logging
import math

from subtitles.models import TranscriptionSegment, RejectionReason
from transcription.repetition_detector import RepetitionDetector
from transcription.microsegment_validator import MicroSegmentValidator

logger = logging.getLogger(__name__)


class TranscriptionCandidateSelector:
    """
    Compara múltiplas hipóteses de transcrição (primeira passagem, segunda passagem, etc.)
    e seleciona a melhor hipótese dando prioridade à evidência acústica do áudio.
    """

    @classmethod
    def select_best_candidate(
        cls,
        candidates: Sequence[TranscriptionSegment],
        language: str = "ja"
    ) -> tuple[TranscriptionSegment | None, str | None]:
        """
        Retorna (melhor_segmento, rejection_reason). Se todos os candidatos forem inválidos, retorna (None, motivo).
        """
        if not candidates:
            return None, RejectionReason.NON_SPEECH

        valid_scored_candidates: list[tuple[float, TranscriptionSegment]] = []

        from core.config import FEATURE_FLAGS
        from japanese.jav_profile import is_pure_non_lexical_vocalization, contains_real_lexical_content

        is_jav = (language == "ja" and getattr(FEATURE_FLAGS, "is_jav_profile", False))

        for cand in candidates:
            # 1. Filtro rígido de repetição extrema
            is_rep, rep_reason = RepetitionDetector.is_extreme_repetition(cand.final_text)
            if is_rep:
                logger.debug(f"[CANDIDATE REJEITADO] Loop de repetição detectado em candidato #{cand.id}: '{cand.final_text}' ({rep_reason})")
                continue

            # 1b. Descartar candidato puramente não-léxico (gemido/respiração pura) se flag desativada
            if language == "ja" and not FEATURE_FLAGS.include_non_lexical_vocalizations:
                if is_pure_non_lexical_vocalization(cand.final_text):
                    logger.debug(f"[CANDIDATE REJEITADO] Vocalização não-léxica pura #{cand.id}: '{cand.final_text}'")
                    continue

            # 2. Filtro de microsegmentos e taxa impossível
            is_phys_valid, phys_reason = MicroSegmentValidator.validate(cand, language=language)
            if not is_phys_valid:
                logger.debug(f"[CANDIDATE REJEITADO] Taxa/Duração inválida em candidato #{cand.id}: '{cand.final_text}' ({phys_reason})")
                continue

            # 3. Cálculo de Score Acústico e Composto
            # logprob tipicamente varia de -0.1 (excelente) a -1.5 (muito ruim)
            logprob = cand.avg_logprob
            acoustic_prob = max(0.0, min(1.0, math.exp(logprob))) if logprob <= 0 else 1.0
            # No perfil JAV, atenua penalidade de no_speech_prob para sussurros/ruído mecânico
            ns_factor = max(0.20, 1.0 - (cand.no_speech_prob * (0.75 if is_jav else 1.0)))
            acoustic_weight = acoustic_prob * ns_factor

            word_score = 0.8
            if cand.words:
                w_probs = [w.probability for w in cand.words]
                word_score = sum(w_probs) / len(w_probs)

            # Score composto mantendo prioridade acústica majoritária (70%+)
            if is_jav:
                lexical_bonus = 0.04 if contains_real_lexical_content(cand.final_text) else 0.0
                score = (acoustic_weight * 0.46) + (word_score * 0.34) + (cand.confidence_score * 0.20) + lexical_bonus
            else:
                score = (acoustic_weight * 0.50) + (word_score * 0.30) + (cand.confidence_score * 0.20)

            valid_scored_candidates.append((score, cand))

        if not valid_scored_candidates:
            # Nenhuma hipótese atende aos critérios mínimos de fala válida
            return None, RejectionReason.LOW_ACOUSTIC_CONFIDENCE

        # Ordenar pelo maior score composto
        valid_scored_candidates.sort(key=lambda x: x[0], reverse=True)
        best_score, best_candidate = valid_scored_candidates[0]

        # Se o melhor candidato tiver score crítico (< 0.18), é preferível não gerar legenda
        if best_score < 0.18:
            logger.info(f"[CANDIDATE REJEITADO] Score composto acústico crítico ({best_score:.2f}) -> Descartando fala duvidosa: '{best_candidate.text}'")
            return None, RejectionReason.LOW_ACOUSTIC_CONFIDENCE

        return best_candidate, None
