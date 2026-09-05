"""
Testes de deduplicação e eliminação de alucinações repetitivas.
"""

import pytest
from subtitles.models import TranscriptionSegment
from subtitles.deduplicator import SegmentDeduplicator, text_similarity


def test_text_similarity():
    assert text_similarity("Hello world", "hello world") == 1.0
    assert text_similarity("Hello world!", "Hello world.") > 0.90
    assert text_similarity("Good morning", "Completely different") < 0.30


def test_deduplicate_overlapping_chunks():
    # Chunk 1 termina aos 240s
    seg1 = TranscriptionSegment(
        id=1,
        start=236.0,
        end=239.5,
        text="This is the boundary sentence."
    )
    # Chunk 2 inicia aos 238s (overlap de 2s) e repete a mesma frase
    seg2 = TranscriptionSegment(
        id=2,
        start=236.2,
        end=239.4,
        text="This is the boundary sentence."
    )
    seg3 = TranscriptionSegment(
        id=3,
        start=240.0,
        end=243.0,
        text="This is a new sentence in chunk 2."
    )

    deduped = SegmentDeduplicator.deduplicate([seg1, seg2, seg3])
    assert len(deduped) == 2
    assert deduped[0].text == "This is the boundary sentence."
    assert deduped[1].text == "This is a new sentence in chunk 2."


def test_remove_cyclic_hallucination():
    hallucinating_seg = TranscriptionSegment(
        id=1,
        start=50.0,
        end=60.0,
        text="Thank you. Thank you. Thank you. Thank you. Thank you. Thank you."
    )
    normal_seg = TranscriptionSegment(
        id=2,
        start=62.0,
        end=65.0,
        text="Real dialogue continues here."
    )

    deduped = SegmentDeduplicator.deduplicate([hallucinating_seg, normal_seg])
    assert len(deduped) == 1
    assert deduped[0].text == "Real dialogue continues here."
