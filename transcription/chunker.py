"""
Orquestrador de blocos temporais (ChunkManager) e mapeamento de offsets absolutos.
"""

from dataclasses import dataclass, replace
from typing import Sequence
import logging

from core.config import AUDIO_CONFIG
from subtitles.models import TranscriptionSegment, WordTiming

logger = logging.getLogger(__name__)


@dataclass
class AudioChunk:
    """Definição de um intervalo temporal de processamento."""
    index: int
    start_sec: float
    end_sec: float
    is_last: bool

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


class ChunkManager:
    """Calcula e planeja janelas de processamento de áudio sem sobrecarregar a memória."""

    def __init__(
        self,
        chunk_duration_sec: float = AUDIO_CONFIG.chunk_duration_sec,
        overlap_sec: float = AUDIO_CONFIG.chunk_overlap_sec
    ):
        self.chunk_duration_sec = max(30.0, chunk_duration_sec)
        self.overlap_sec = max(0.0, overlap_sec)

    def plan_chunks(
        self,
        total_duration_sec: float,
        start_from_sec: float = 0.0
    ) -> list[AudioChunk]:
        """Gera a lista de chunks sequenciais a serem processados."""
        if total_duration_sec <= 0.0:
            return []

        chunks: list[AudioChunk] = []
        curr_start = max(0.0, start_from_sec)
        chunk_idx = 0

        # Se estiver retomando, estimar o índice inicial de chunk
        if start_from_sec > 0.0:
            chunk_idx = int(start_from_sec // self.chunk_duration_sec)

        step = self.chunk_duration_sec - self.overlap_sec

        while curr_start < total_duration_sec:
            curr_end = min(total_duration_sec, curr_start + self.chunk_duration_sec)
            is_last = curr_end >= total_duration_sec

            chunks.append(AudioChunk(
                index=chunk_idx,
                start_sec=curr_start,
                end_sec=curr_end,
                is_last=is_last
            ))

            chunk_idx += 1
            if is_last:
                break
            curr_start += step

        logger.info(f"Planejamento de chunks: {len(chunks)} bloco(s) de ~{self.chunk_duration_sec:.0f}s para {total_duration_sec:.1f}s de vídeo.")
        return chunks

    @staticmethod
    def map_to_absolute_segments(
        segments: Sequence[TranscriptionSegment],
        chunk_start_sec: float
    ) -> list[TranscriptionSegment]:
        """
        Aplica o offset absoluto de tempo (chunk_start_sec) aos timestamps locais
        retornados pelo Whisper para garantir precisão cronológica em relação ao vídeo completo.
        Preserva 100% dos metadados originais (confidence, scores, reviewed_text, suspicion, origin, etc.).
        """
        abs_segments: list[TranscriptionSegment] = []

        for seg in segments:
            abs_start = chunk_start_sec + seg.start
            abs_end = chunk_start_sec + seg.end

            abs_words: list[WordTiming] = []
            for w in seg.words:
                abs_words.append(WordTiming(
                    word=w.word,
                    start=chunk_start_sec + w.start,
                    end=chunk_start_sec + w.end,
                    probability=w.probability
                ))

            # Mapear recursivamente hipóteses alternativas se existirem
            abs_alts: list[TranscriptionSegment] = []
            if seg.alternative_hypotheses:
                abs_alts = ChunkManager.map_to_absolute_segments(
                    seg.alternative_hypotheses,
                    chunk_start_sec
                )

            # Preserva integralmente todos os metadados existentes sem recriação manual destrutiva
            abs_seg = replace(
                seg,
                start=abs_start,
                end=abs_end,
                words=abs_words,
                alternative_hypotheses=abs_alts
            )
            abs_segments.append(abs_seg)

        return abs_segments
