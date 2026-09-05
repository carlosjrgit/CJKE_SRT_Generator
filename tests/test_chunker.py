"""
Testes do ChunkManager e mapeamento de offsets de tempo absoluto.
"""

import pytest
from transcription.chunker import ChunkManager
from subtitles.models import TranscriptionSegment, WordTiming


def test_chunk_planning_short_and_long():
    chunker = ChunkManager(chunk_duration_sec=240.0, overlap_sec=2.0)

    # Vídeo curto (100 segundos)
    chunks_short = chunker.plan_chunks(total_duration_sec=100.0)
    assert len(chunks_short) == 1
    assert chunks_short[0].start_sec == 0.0
    assert chunks_short[0].end_sec == 100.0
    assert chunks_short[0].is_last is True

    # Vídeo longo (10 horas = 36000 segundos)
    chunks_long = chunker.plan_chunks(total_duration_sec=36000.0)
    assert len(chunks_long) > 100
    assert chunks_long[0].start_sec == 0.0
    assert chunks_long[0].end_sec == 240.0
    assert chunks_long[-1].is_last is True
    assert chunks_long[-1].end_sec == 36000.0


def test_chunk_planning_resume():
    chunker = ChunkManager(chunk_duration_sec=240.0, overlap_sec=2.0)
    # Retomando a partir de 1000s
    chunks_resume = chunker.plan_chunks(total_duration_sec=3000.0, start_from_sec=1000.0)
    assert chunks_resume[0].start_sec == 1000.0
    assert chunks_resume[0].index == int(1000 // 240)


def test_map_to_absolute_segments():
    local_words = [
        WordTiming(word="Hello", start=1.5, end=2.0),
        WordTiming(word="world", start=2.1, end=2.8),
    ]
    local_seg = TranscriptionSegment(
        id=1,
        start=1.5,
        end=2.8,
        text="Hello world",
        words=local_words
    )

    chunk_offset = 7200.0  # 2 horas de vídeo
    abs_segs = ChunkManager.map_to_absolute_segments([local_seg], chunk_start_sec=chunk_offset)

    assert len(abs_segs) == 1
    assert abs_segs[0].start == 7201.5
    assert abs_segs[0].end == 7202.8
    assert abs_segs[0].words[0].start == 7201.5
    assert abs_segs[0].words[1].end == 7202.8
