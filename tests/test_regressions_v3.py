"""
Suíte de testes de regressão específica (V3) cobrindo:
1. Rejeição de loops e sequências degeneradas (ららら..., うぅぅ..., あ〜〜...)
2. Rejeição de microsegmentos e taxas impossíveis de texto
3. Descarte de vocalizações não-léxicas pelo SpeechGate
4. Prioridade acústica no CandidateSelector
5. Deduplicação de sobreposições pelo OverlapResolver
6. Preservação integral de nomes próprios (白石舞), termos contextuais (満員列車) e Kansai-ben
"""

import pytest
from subtitles.models import TranscriptionSegment, WordTiming, ConfidenceLevel, RejectionReason
from transcription.repetition_detector import RepetitionDetector
from transcription.microsegment_validator import MicroSegmentValidator
from transcription.speech_gate import SpeechGate, GateDecision
from transcription.candidate_selector import TranscriptionCandidateSelector
from subtitles.overlap_resolver import OverlapResolver
from subtitles.segmenter import SubtitleSegmenter


def test_repetition_detector_catches_extreme_loops():
    loops = [
        "ららららららららららららららら",
        "うぅぅぅぅぅぅぅぅぅぅぅ",
        "あ〜〜〜〜〜〜〜〜〜〜〜〜",
        "ああああああああああ",
        "なになになになになに",
        "たたたたたたたたたた",
    ]
    for loop in loops:
        is_rep, reason = RepetitionDetector.is_extreme_repetition(loop)
        assert is_rep is True, f"Deveria ter detectado repetição em '{loop}'"
        assert reason is not None


def test_repetition_detector_preserves_natural_japanese():
    natural_words = [
        "いやいや",
        "まあまあ",
        "ドキドキ",
        "ワクワク",
        "バイバイ",
        "どんどん",
        "ますます",
        "だんだん",
        "いろいろ",
        "時々",
        "人々",
    ]
    for word in natural_words:
        is_rep, reason = RepetitionDetector.is_extreme_repetition(word)
        assert is_rep is False, f"Não deveria rejeitar palavra legítima '{word}'"
        assert reason is None


def test_microsegment_validator_rejects_impossible_rate():
    # 0.20 segundos contendo 20 caracteres = 100 caracteres/segundo (impossível para fala humana)
    seg = TranscriptionSegment(
        id=1,
        start=10.0,
        end=10.20,
        text="これはテスト文章でありえない速度です",
        avg_logprob=-1.20,
        confidence_score=0.30,
    )
    is_valid, reason = MicroSegmentValidator.validate(seg)
    assert is_valid is False
    assert reason == RejectionReason.IMPOSSIBLE_TEXT_RATE


def test_microsegment_validator_rejects_unstable_micro_segment():
    # 0.25s com baixa confiança
    seg = TranscriptionSegment(
        id=2,
        start=5.0,
        end=5.25,
        text="あ",
        avg_logprob=-1.10,
        confidence_score=0.40,
        no_speech_prob=0.50,
    )
    is_valid, reason = MicroSegmentValidator.validate(seg)
    assert is_valid is False
    assert reason == RejectionReason.MICRO_SEGMENT


def test_microsegment_validator_preserves_normal_segment():
    # 2.5s com 12 caracteres (4.8 chars/s - fala perfeitamente normal)
    seg = TranscriptionSegment(
        id=3,
        start=1.0,
        end=3.5,
        text="明日は晴れるといいね",
        avg_logprob=-0.15,
        confidence_score=0.95,
        no_speech_prob=0.01,
    )
    is_valid, reason = MicroSegmentValidator.validate(seg)
    assert is_valid is True
    assert reason is None


def test_speech_gate_discards_non_lexical_vocalizations():
    # Vocalizações puras sem palavras
    vocalizations = [
        "あーーーーーーー",
        "ん〜〜〜〜",
        "うぐぅ",
        "はぁぁ",
        "ふぅぅ",
    ]
    for voc in vocalizations:
        seg = TranscriptionSegment(
            id=4,
            start=0.0,
            end=1.2,
            text=voc,
            avg_logprob=-0.70,
            confidence_score=0.50,
            no_speech_prob=0.30,
        )
        decision = SpeechGate.evaluate(seg)
        assert decision == GateDecision.NON_SPEECH, f"Deveria ter classificado '{voc}' como NON_SPEECH"


def test_speech_gate_accepts_genuine_speech():
    seg = TranscriptionSegment(
        id=5,
        start=0.0,
        end=2.0,
        text="はい、分かりました。",
        avg_logprob=-0.10,
        confidence_score=0.98,
        no_speech_prob=0.01,
    )
    decision = SpeechGate.evaluate(seg)
    assert decision == GateDecision.SPEECH


def test_candidate_selector_gives_priority_to_acoustic_evidence():
    # Candidato 1: Evidência acústica alta
    cand1 = TranscriptionSegment(
        id=10,
        start=0.0,
        end=2.0,
        text="満員列車に乗りました",
        avg_logprob=-0.12,
        no_speech_prob=0.01,
        confidence_score=0.95,
    )
    # Candidato 2: Texto modificado mas com acústica fraca
    cand2 = TranscriptionSegment(
        id=10,
        start=0.0,
        end=2.0,
        text="前に寝車に乗りました",
        avg_logprob=-1.40,
        no_speech_prob=0.45,
        confidence_score=0.35,
    )

    best, reason = TranscriptionCandidateSelector.select_best_candidate([cand1, cand2], language="ja")
    assert best == cand1
    assert best.text == "満員列車に乗りました"


def test_candidate_selector_disqualifies_extreme_repetition():
    cand_loop = TranscriptionSegment(
        id=11,
        start=0.0,
        end=2.0,
        text="ららららららららららら",
        avg_logprob=-0.50,
        confidence_score=0.40,
    )
    best, reason = TranscriptionCandidateSelector.select_best_candidate([cand_loop], language="ja")
    assert best is None
    assert reason == RejectionReason.LOW_ACOUSTIC_CONFIDENCE


def test_overlap_resolver_removes_chunk_boundary_duplicates():
    seg1 = TranscriptionSegment(
        id=20,
        start=10.0,
        end=14.0,
        text="おはようございます",
        confidence_score=0.90,
    )
    # seg2 tem o mesmo texto sobreposto na borda
    seg2 = TranscriptionSegment(
        id=21,
        start=13.8,
        end=16.0,
        text="おはようございます",
        confidence_score=0.85,
    )

    resolved = OverlapResolver.resolve_overlaps([seg1, seg2], min_gap_sec=0.040)
    assert len(resolved) == 1
    assert resolved[0].text == "おはようございます"


def test_preserve_v2_improvements_and_kansai_ben():
    """Garante que ganhos da V2 (nomes próprios e Kansai-ben) nunca sejam descartados."""
    phrases = [
        "白石舞",
        "満員列車",
        "そんなん知らんわ！",
        "めっちゃええやん！",
        "あかん、間に合わへん。",
    ]

    segments = [
        TranscriptionSegment(
            id=i,
            start=float(i*3),
            end=float(i*3+2.0),
            text=p,
            avg_logprob=-0.15,
            confidence_score=0.95,
            no_speech_prob=0.02,
        )
        for i, p in enumerate(phrases)
    ]

    segmenter = SubtitleSegmenter(language_code="ja")
    blocks = segmenter.segment(segments)

    assert len(blocks) == 5
    assert blocks[0].text == "白石舞"
    assert blocks[1].text == "満員列車"
    assert "知らんわ" in blocks[2].text
