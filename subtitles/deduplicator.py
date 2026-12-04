"""
Módulo de deduplicação e remoção de redundâncias entre blocos adjacentes e detecção de repetições/alucinações.
"""

from typing import Sequence
import logging
import re
from difflib import SequenceMatcher

from subtitles.models import TranscriptionSegment

logger = logging.getLogger(__name__)


def text_similarity(a: str, b: str) -> float:
    """Calcula similaridade textual normalizada entre 0.0 e 1.0."""
    norm_a = re.sub(r"\s+", "", a.lower().strip())
    norm_b = re.sub(r"\s+", "", b.lower().strip())
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    return SequenceMatcher(None, norm_a, norm_b).ratio()


class SegmentDeduplicator:
    """Elimina sobreposições causadas por overlaps de chunks e alucinações repetitivas."""

    @staticmethod
    def deduplicate(segments: Sequence[TranscriptionSegment]) -> list[TranscriptionSegment]:
        if not segments:
            return []

        # 1. Ordenar cronologicamente
        sorted_segs = sorted(segments, key=lambda s: (s.start, s.end))
        deduped: list[TranscriptionSegment] = []
        last_norm_text = ""
        last_raw_end = -999.0
        same_streak = 0

        for seg in sorted_segs:
            # Filtrar alucinações de repetição cíclica (ex: "Thank you. Thank you. Thank you.")
            if SegmentDeduplicator._is_cyclic_hallucination(seg.text):
                logger.warning(f"Alucinação cíclica detectada e descartada em [{seg.start:.1f}s - {seg.end:.1f}s]: '{seg.text}'")
                continue

            norm_curr = re.sub(r"[\s\.,、。!?！？…\-]+", "", seg.text.lower().strip())

            if not deduped:
                deduped.append(seg)
                last_norm_text = norm_curr
                last_raw_end = seg.end
                same_streak = 1
                continue

            prev = deduped[-1]

            # Verificar sobreposição temporal
            temporal_overlap = min(prev.end, seg.end) - max(prev.start, seg.start)
            sim = text_similarity(prev.text, seg.text)

            # Caso 1: Quase o mesmo timestamp e texto muito similar -> descarte do segundo
            if temporal_overlap > 0.5 and sim >= 0.70:
                logger.debug(f"Removendo segmento duplicado por overlap em {seg.start:.1f}s (similaridade: {sim:.2f})")
                last_raw_end = max(last_raw_end, seg.end)
                continue

            # Caso 2: Segmento contido dentro do anterior com texto similar
            if seg.start >= prev.start and seg.end <= prev.end and sim >= 0.50:
                logger.debug(f"Removendo segmento redundante contido em {seg.start:.1f}s")
                last_raw_end = max(last_raw_end, seg.end)
                continue

            # Caso 3: Eco consecutivo idêntico em janelas adjacentes (ex: "うまく気持ちいい" x3 ou "ああ" x2)
            if norm_curr and norm_curr == last_norm_text:
                gap_from_last = seg.start - last_raw_end
                same_streak += 1
                last_raw_end = max(last_raw_end, seg.end)
                # Interjeições de 1-2 chars repetidas em sequência próxima (< 2.5s),
                # eco imediato de frase (>= 4 chars, gap < 0.8s) ou 3ª+ cópia seguida (< 4.0s)
                if (
                    (len(norm_curr) <= 2 and gap_from_last < 2.5)
                    or (len(norm_curr) >= 4 and gap_from_last < 0.8)
                    or (same_streak >= 3 and gap_from_last < 4.0)
                ):
                    logger.debug(
                        f"Removendo eco consecutivo idêntico em {seg.start:.1f}s "
                        f"(gap={gap_from_last:.2f}s, repetição #{same_streak}): '{seg.text}'"
                    )
                    continue
            else:
                last_norm_text = norm_curr
                last_raw_end = seg.end
                same_streak = 1

            deduped.append(seg)

        return deduped

    @staticmethod
    def _is_cyclic_hallucination(text: str) -> bool:
        """Detecta repetições anômalas de palavras ou frases."""
        clean = text.strip()
        if not clean:
            return False

        # Caso clássico: mesma frase curta repetida 3+ vezes
        words = clean.split()
        if len(words) >= 6:
            # Verificar se a primeira metade é idêntica à segunda metade
            half = len(words) // 2
            first_half = " ".join(words[:half])
            second_half = " ".join(words[half:half*2])
            if text_similarity(first_half, second_half) > 0.90:
                return True

        # Repetição de pontuação ou expressões em CJK (preservando repetições enfáticas JAV válidas)
        if len(clean) >= 15:
            from core.config import FEATURE_FLAGS
            from japanese.jav_profile import is_legitimate_emphatic_repetition
            if getattr(FEATURE_FLAGS, "is_jav_profile", False) and is_legitimate_emphatic_repetition(clean):
                return False
            # Verificar se os primeiros 5 caracteres se repetem ciclicamente
            chunk_5 = clean[:5]
            if clean.count(chunk_5) >= 3:
                return True

        return False
