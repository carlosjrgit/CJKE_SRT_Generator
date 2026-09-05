"""
Validador rigoroso de integridade estrutural e temporal de legendas SRT.
"""

from typing import Sequence
import logging

from subtitles.models import SubtitleBlock

logger = logging.getLogger(__name__)


class SubtitleValidator:
    """Valida se uma coleção de blocos de legenda atende a todos os critérios da especificação SRT."""

    @staticmethod
    def validate(blocks: Sequence[SubtitleBlock]) -> tuple[bool, list[str]]:
        errors: list[str] = []

        if not blocks:
            return True, []

        prev_end = -1.0
        prev_start = -1.0

        for i, b in enumerate(blocks, start=1):
            # 1. Checar índice sequencial
            if b.index != i:
                errors.append(f"Bloco {i}: índice incorreto (esperado {i}, obtido {b.index}).")

            # 2. Checar início e fim
            if b.start < 0:
                errors.append(f"Bloco {i}: timestamp inicial negativo ({b.start:.3f}s).")
            if b.end <= b.start:
                errors.append(f"Bloco {i}: fim ({b.end:.3f}s) menor ou igual ao início ({b.start:.3f}s).")

            # 3. Checar texto
            if not b.text or not b.text.strip():
                errors.append(f"Bloco {i}: conteúdo de texto vazio.")

            # 4. Checar ordem cronológica
            if b.start < prev_start:
                errors.append(f"Bloco {i}: quebra de ordem cronológica (início {b.start:.3f}s anterior a {prev_start:.3f}s).")

            prev_start = b.start
            prev_end = b.end

        is_valid = len(errors) == 0
        if not is_valid:
            logger.warning(f"Validação SRT encontrou {len(errors)} inconsistência(s).")
        return is_valid, errors
