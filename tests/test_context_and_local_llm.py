"""
Testes unitários para o gerenciador de contexto e provedor de LLM local (Ollama).
"""

import pytest
from subtitles.models import TranscriptionSegment, ConfidenceLevel
from context.context_manager import ContextManager, ConversationState
from context.local_llm import OllamaProvider, ReviewResult


def test_context_manager_sliding_window():
    segments = [
        TranscriptionSegment(id=i, start=float(i*2), end=float(i*2+2), text=f"Fala {i}")
        for i in range(10)
    ]
    ctx_mgr = ContextManager(window_size=3)

    prev_segs, target, next_segs = ctx_mgr.get_sliding_window(segments, target_index=5)

    assert target.id == 5
    assert len(prev_segs) == 3
    assert [s.id for s in prev_segs] == [2, 3, 4]
    assert len(next_segs) == 3
    assert [s.id for s in next_segs] == [6, 7, 8]


def test_context_manager_prompt_formatting():
    prev = [TranscriptionSegment(id=1, start=0.0, end=2.0, text="こんにちは")]
    target = TranscriptionSegment(
        id=2,
        start=2.0,
        end=4.0,
        text="お元気ですか",
        confidence_score=0.92,
        confidence_level=ConfidenceLevel.HIGH,
    )
    next_s = [TranscriptionSegment(id=3, start=4.0, end=6.0, text="はい、元気です")]

    ctx_mgr = ContextManager(window_size=2)
    prompt = ctx_mgr.format_context_prompt(prev, target, next_s)

    assert "[CONTEXTO ANTERIOR]" in prompt
    assert "こんにちは" in prompt
    assert "[FALA ATUAL SOB ANÁLISE - TARGET]" in prompt
    assert "お元気ですか" in prompt
    assert "[CONTEXTO POSTERIOR]" in prompt
    assert "はい、元気です" in prompt


def test_ollama_provider_json_parsing_success():
    raw_json = """
    ```json
    {
      "status": "REPLACE",
      "original": "機会",
      "corrected": "機械",
      "confidence": 0.95,
      "reason": "Correção de homófono pelo contexto de fábrica",
      "suspected_asr_error": true
    }
    ```
    """
    res = OllamaProvider._parse_json_response(raw_json, "機会")

    assert res is not None
    assert res.status == "REPLACE"
    assert res.corrected == "機械"
    assert res.confidence == 0.95
    assert res.suspected_asr_error is True


def test_ollama_provider_json_parsing_invalid_fallback():
    raw_invalid = "Esta é uma resposta de texto puro sem formato JSON."
    res = OllamaProvider._parse_json_response(raw_invalid, "オリジナル")

    assert res is None


def test_ollama_provider_high_confidence_never_altered():
    provider = OllamaProvider(base_url="http://invalid-fake-host:99999")
    seg = TranscriptionSegment(
        id=1,
        start=0.0,
        end=2.0,
        text="確実な日本語です",
        confidence_score=0.98,
        confidence_level=ConfidenceLevel.HIGH,
        is_suspicious=False,
    )

    # Segmento de alta confiança deve retornar imediatamente KEEP sem nem tentar rede
    res = provider.review_segment(seg, "prompt")
    assert res.status == "KEEP"
    assert res.corrected == "確実な日本語です"
