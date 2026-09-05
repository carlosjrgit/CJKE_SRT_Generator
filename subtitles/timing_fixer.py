"""
Módulo de pós-processamento e ajuste fino de sincronização temporal (TimingFixer).
Inspirado nos algoritmos de 'SpeechToTextTimingFixer' e 'TimeCodesBeautifier' do Subtitle Edit.
"""

from typing import Sequence
import logging

from subtitles.models import SubtitleBlock

logger = logging.getLogger(__name__)

# Configurações padrão de sincronização profissional (padrão de estúdio e Subtitle Edit)
DEFAULT_MIN_GAP_SEC = 0.040       # 40ms (~1 frame a 24/25 fps) para evitar colisão visual
DEFAULT_MIN_DURATION_SEC = 0.800  # 800ms mínimo de exibição para leitura confortável
DEFAULT_MAX_DURATION_SEC = 7.000  # 7000ms máximo para evitar que a legenda fique congelada


class TimingFixer:
    """
    Ajusta e refina os timestamps das legendas para garantir sincronia milimétrica,
    ordenação rigorosa, ausência de sobreposições e espaçamento ideal entre falas.
    """

    @classmethod
    def fix_timings(
        cls,
        blocks: Sequence[SubtitleBlock],
        min_gap_sec: float = DEFAULT_MIN_GAP_SEC,
        min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
        max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    ) -> list[SubtitleBlock]:
        """
        Executa o pipeline completo de correção de tempo:
        1. Filtra blocos inválidos ou vazios.
        2. Ordena cronologicamente e elimina sobreposições (Sort and Remove Overlaps).
        3. Aplica limites de duração mínima e máxima respeitando vizinhos.
        4. Garante gap de respiro entre legendas adjacentes e renumera os índices.
        """
        if not blocks:
            return []

        # 1. Filtrar blocos válidos
        valid_blocks = [
            b for b in blocks
            if b.text and b.text.strip() and b.end > b.start
        ]
        if not valid_blocks:
            return []

        # 2. Ordenar e remover sobreposições
        no_overlaps = cls.sort_and_remove_overlaps(
            valid_blocks,
            min_gap_sec=min_gap_sec,
            min_duration_sec=min_duration_sec
        )

        # 3. Aplicar limites de duração
        duration_fixed = cls.enforce_duration_limits(
            no_overlaps,
            min_gap_sec=min_gap_sec,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec
        )

        # 4. Renumerar índices sequenciais
        result: list[SubtitleBlock] = []
        for idx, b in enumerate(duration_fixed, start=1):
            result.append(SubtitleBlock(
                index=idx,
                start=round(b.start, 3),
                end=round(b.end, 3),
                text=b.text.strip()
            ))

        return result

    @classmethod
    def sort_and_remove_overlaps(
        cls,
        blocks: Sequence[SubtitleBlock],
        min_gap_sec: float = DEFAULT_MIN_GAP_SEC,
        min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    ) -> list[SubtitleBlock]:
        """
        Ordena as legendas por início e trunca sobreposições temporais.
        Espelha a lógica do 'SpeechToTextTimingFixer.SortAndRemoveOverlaps' do Subtitle Edit.
        """
        if not blocks:
            return []

        # Ordenar por tempo de início e depois por fim
        sorted_blocks = sorted(blocks, key=lambda b: (b.start, b.end))
        processed: list[SubtitleBlock] = [
            SubtitleBlock(
                index=sorted_blocks[0].index,
                start=sorted_blocks[0].start,
                end=sorted_blocks[0].end,
                text=sorted_blocks[0].text
            )
        ]

        for curr in sorted_blocks[1:]:
            prev = processed[-1]

            # Caso haja sobreposição temporal (curr inicia antes do fim do anterior)
            if curr.start < prev.end:
                if curr.start > prev.start:
                    # Truncar o anterior antes do início do atual com margem de gap
                    new_prev_end = max(prev.start + 0.200, curr.start - min_gap_sec)
                    prev.end = new_prev_end

                    # Se após truncar ainda houver colisão, ajustar o início do atual
                    if curr.start <= prev.end:
                        curr_dur = max(0.200, curr.end - curr.start)
                        curr_start = prev.end + min_gap_sec
                        curr_end = max(curr_start + 0.200, curr_start + curr_dur)
                        processed.append(SubtitleBlock(
                            index=curr.index,
                            start=curr_start,
                            end=curr_end,
                            text=curr.text
                        ))
                    else:
                        processed.append(SubtitleBlock(
                            index=curr.index,
                            start=curr.start,
                            end=max(curr.start + 0.200, curr.end),
                            text=curr.text
                        ))
                else:
                    # Compartilham exatamente o mesmo início: deslocar o atual para depois do anterior
                    curr_dur = max(0.200, curr.end - curr.start)
                    curr_start = prev.end + min_gap_sec
                    curr_end = curr_start + curr_dur
                    processed.append(SubtitleBlock(
                        index=curr.index,
                        start=curr_start,
                        end=curr_end,
                        text=curr.text
                    ))
            else:
                # Sem sobreposição: verificar se precisa de gap mínimo caso estejam colados
                if curr.start - prev.end < min_gap_sec:
                    # Se estão a menos de 40ms, puxar o fim do anterior ligeiramente se possível
                    if (prev.end - prev.start) > (min_duration_sec + min_gap_sec):
                        prev.end = curr.start - min_gap_sec

                processed.append(SubtitleBlock(
                    index=curr.index,
                    start=curr.start,
                    end=max(curr.start + 0.200, curr.end),
                    text=curr.text
                ))

        return processed

    @classmethod
    def enforce_duration_limits(
        cls,
        blocks: Sequence[SubtitleBlock],
        min_gap_sec: float = DEFAULT_MIN_GAP_SEC,
        min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
        max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    ) -> list[SubtitleBlock]:
        """
        Ajusta durações para que nenhuma legenda seja curta demais para ler
        nem excessivamente longa na tela.
        """
        if not blocks:
            return []

        adjusted: list[SubtitleBlock] = []
        n = len(blocks)

        for i, b in enumerate(blocks):
            start = b.start
            end = b.end
            duration = end - start

            # Limite máximo de duração
            if duration > max_duration_sec:
                end = start + max_duration_sec
                duration = max_duration_sec

            # Limite mínimo de duração (estender o fim se houver espaço até a próxima fala)
            if duration < min_duration_sec:
                desired_end = start + min_duration_sec
                if i + 1 < n:
                    next_start = blocks[i + 1].start
                    # Não invadir o próximo bloco + gap
                    max_allowed_end = next_start - min_gap_sec
                    if max_allowed_end > start:
                        end = min(desired_end, max_allowed_end)
                    else:
                        end = max(start + 0.150, next_start - 0.010)
                else:
                    end = desired_end

            adjusted.append(SubtitleBlock(
                index=b.index,
                start=start,
                end=end,
                text=b.text
            ))

        return adjusted
