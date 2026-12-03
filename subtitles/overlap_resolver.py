"""
Resolvedor de sobreposição temporal (OverlapResolver) e deduplicação de palavras nas bordas de chunks.
"""

from typing import Sequence
import logging
from difflib import SequenceMatcher

from subtitles.models import TranscriptionSegment, RejectionReason

logger = logging.getLogger(__name__)


class OverlapResolver:
    """
    Detecta e resolve sobreposições temporais geradas por margens de segurança de chunks
    ou expansão de fatias de retranscrição, eliminando duplicações de palavras.
    """

    @classmethod
    def resolve_overlaps(
        cls,
        segments: Sequence[TranscriptionSegment],
        min_gap_sec: float = 0.040
    ) -> list[TranscriptionSegment]:
        """
        Garante que os segmentos não se sobreponham e remove palavras duplicadas na junção.
        """
        if not segments or len(segments) <= 1:
            return list(segments)

        # Ordenar por tempo de início
        sorted_segs = sorted(segments, key=lambda s: (s.start, s.end))
        resolved: list[TranscriptionSegment] = []

        for curr in sorted_segs:
            if not resolved:
                resolved.append(curr)
                continue

            prev = resolved[-1]

            # Verificar se há colisão temporal
            if curr.start < prev.end:
                overlap_sec = prev.end - curr.start
                logger.debug(f"[OVERLAP] Sobreposição de {overlap_sec:.3f}s detectada entre #{prev.id} e #{curr.id}")

                # 1. Se os textos forem idênticos ou quase idênticos (duplicata de borda de chunk)
                sim = SequenceMatcher(None, prev.text.strip(), curr.text.strip()).ratio()
                if sim > 0.80:
                    # Manter o que tiver maior confiança acústica
                    if curr.confidence_score > prev.confidence_score:
                        resolved[-1] = curr
                    continue

                # 2. Se o segmento atual estiver completamente dentro do anterior
                if curr.end <= prev.end:
                    from core.config import FEATURE_FLAGS
                    prev_txt = prev.final_text.strip()
                    curr_txt = curr.final_text.strip()
                    # Se forem falas CLARAMENTE DISTINTAS (sobreposição vocal simultânea de 2 participantes),
                    # preservar ambas em formato de diálogo multi-falante em vez de descartar o 2º participante.
                    if (
                        getattr(FEATURE_FLAGS, "preserve_overlapping_dialogue", False)
                        and sim < 0.40
                        and prev_txt
                        and curr_txt
                        and curr_txt not in prev_txt
                        and curr.confidence_score >= 0.45
                    ):
                        line_a = prev_txt if prev_txt.startswith("-") else f"- {prev_txt}"
                        line_b = curr_txt if curr_txt.startswith("-") else f"- {curr_txt}"
                        merged_text = f"{line_a}\n{line_b}"
                        prev.reviewed_text = merged_text
                        logger.debug(
                            f"[OVERLAP] Sobreposição simultânea de 2 falas preservada em diálogo: '{merged_text}'"
                        )
                        continue

                    if prev.confidence_score >= curr.confidence_score:
                        continue
                    else:
                        resolved[-1] = curr
                        continue

                # 3. Truncar o final do anterior para dar espaço ao atual com o gap mínimo
                adjusted_prev_end = max(prev.start + 0.10, curr.start - min_gap_sec)
                prev.end = adjusted_prev_end

                # Truncar também palavras do prev se ultrapassarem o novo end
                if prev.words:
                    prev.words = [w for w in prev.words if w.start < adjusted_prev_end]
                    for w in prev.words:
                        if w.end > adjusted_prev_end:
                            w.end = adjusted_prev_end

            resolved.append(curr)

        return resolved
