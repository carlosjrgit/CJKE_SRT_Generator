"""
Bateria de testes automatizados para validação das 37 diretrizes de precisão ASR.
Verifica integridade de metadados, chegada de reviewed_text ao SRT, SpeechGate adaptativo,
preservação de microfalas e Kansai-ben, Coverage Map, e compatibilidade multilíngue.
"""

import pytest
import numpy as np
from pathlib import Path

from subtitles.models import (
    TranscriptionSegment,
    WordTiming,
    ConfidenceLevel,
    RejectionReason,
    SubtitleBlock,
)
from transcription.chunker import ChunkManager
from subtitles.segmenter import SubtitleSegmenter
from subtitles.srt_writer import SRTWriter
from transcription.speech_gate import SpeechGate, GateDecision
from transcription.microsegment_validator import MicroSegmentValidator
from transcription.coverage_map import SpeechCoverageMap
from transcription.recovery import MissingSpeechRecoveryPass
from media.acoustic_profile import AcousticProfile, AcousticProfileAnalyzer
from japanese.validator import JapaneseTranscriptValidator
from japanese.morphology import KANSAI_MARKERS
from persistence.checkpoint_mgr import CheckpointManager


# ==============================================================================
# TESTE 1: map_to_absolute_segments preserva todos os metadados
# ==============================================================================
def test_map_to_absolute_segments_preserves_all_metadata():
    alt_seg = TranscriptionSegment(
        id=99,
        start=1.0,
        end=2.0,
        text="代替テキスト",
        confidence_score=0.75,
        origin="RETRY",
    )

    original = TranscriptionSegment(
        id=42,
        start=2.5,
        end=5.5,
        text="元テキスト",
        words=[WordTiming(word="元", start=2.5, end=3.5, probability=0.9)],
        no_speech_prob=0.08,
        avg_logprob=-0.22,
        compression_ratio=1.1,
        confidence_score=0.91,
        confidence_level=ConfidenceLevel.HIGH,
        is_suspicious=True,
        suspicion_reasons=["Teste de suspeita"],
        alternative_hypotheses=[alt_seg],
        speaker_id="SPK_1",
        morphology_tokens=[{"surface": "元", "pos": "名詞"}],
        reviewed_text="修正テキスト",
        is_rejected=False,
        rejection_reason=None,
        acoustic_score=0.045,
        origin="RECOVERY",
    )

    offset = 100.0
    mapped_list = ChunkManager.map_to_absolute_segments([original], chunk_start_sec=offset)

    assert len(mapped_list) == 1
    mapped = mapped_list[0]

    # Timestamps alterados
    assert mapped.start == 102.5
    assert mapped.end == 105.5
    assert mapped.words[0].start == 102.5
    assert mapped.words[0].end == 103.5

    # Hipótese alternativa teve timestamps mapeados recursivamente
    assert len(mapped.alternative_hypotheses) == 1
    assert mapped.alternative_hypotheses[0].start == 101.0
    assert mapped.alternative_hypotheses[0].end == 102.0

    # Todos os demais metadados preservados intactos
    assert mapped.id == 42
    assert mapped.text == "元テキスト"
    assert mapped.reviewed_text == "修正テキスト"
    assert mapped.final_text == "修正テキスト"
    assert mapped.confidence_score == 0.91
    assert mapped.confidence_level == ConfidenceLevel.HIGH
    assert mapped.is_suspicious is True
    assert mapped.suspicion_reasons == ["Teste de suspeita"]
    assert mapped.speaker_id == "SPK_1"
    assert mapped.morphology_tokens == [{"surface": "元", "pos": "名詞"}]
    assert mapped.acoustic_score == 0.045
    assert mapped.origin == "RECOVERY"


# ==============================================================================
# TESTE 2: reviewed_text chega ao SRT (ex: 機会 -> 機械)
# ==============================================================================
def test_reviewed_text_reaches_srt_output(tmp_path):
    seg = TranscriptionSegment(
        id=1,
        start=1.0,
        end=3.0,
        text="機会",  # Erro de homófono original
        reviewed_text="機械",  # Correção contextual aprovada
        words=[WordTiming(word="機会", start=1.0, end=3.0, probability=0.85)],
    )

    segmenter = SubtitleSegmenter(language_code="ja")
    blocks = segmenter.segment([seg])

    assert len(blocks) == 1
    assert blocks[0].text == "機械"
    assert "機会" not in blocks[0].text

    srt_path = tmp_path / "test_output.srt"
    SRTWriter.write(blocks, srt_path)

    content = srt_path.read_text(encoding="utf-8")
    assert "機械" in content
    assert "機会" not in content


# ==============================================================================
# TESTE 3: Falas curtas japonesas válidas não são descartadas por duração
# ==============================================================================
@pytest.mark.parametrize("short_text", [
    "うん", "え？", "はい", "何？", "そう", "マジ？", "ほんま？", "そうだね", "いや"
])
def test_legitimate_short_japanese_utterances_are_not_discarded(short_text):
    # Duração curta de 200ms a 300ms com evidência acústica positiva
    seg = TranscriptionSegment(
        id=10,
        start=1.0,
        end=1.25,  # 250ms
        text=short_text,
        confidence_score=0.88,
        no_speech_prob=0.10,
        avg_logprob=-0.25,
    )

    is_valid, reason = MicroSegmentValidator.validate(seg, language="ja")
    assert is_valid is True
    assert reason is None


# ==============================================================================
# TESTE 4: RMS baixo sozinho não resulta automaticamente em NON_SPEECH
# ==============================================================================
def test_low_rms_alone_does_not_trigger_non_speech():
    # Áudio de sussurro / volume muito baixo: RMS = 0.0012 (< 0.002)
    quiet_audio = np.full(1600, 0.0012, dtype=np.float32)

    seg = TranscriptionSegment(
        id=11,
        start=1.0,
        end=2.0,
        text="大丈夫？",
        no_speech_prob=0.15,  # Modelo sabe que é fala
        avg_logprob=-0.40,     # Logprob bom
        confidence_score=0.80,
    )

    # Com piso de ruído conhecido relativo (ex: 0.0008)
    decision = SpeechGate.evaluate(seg, quiet_audio, noise_floor_rms=0.0008)
    assert decision != GateDecision.NON_SPEECH
    assert decision in (GateDecision.SPEECH, GateDecision.UNCERTAIN)


# ==============================================================================
# TESTE 5: Lacuna com evidência de fala entra no Coverage Map
# ==============================================================================
def test_untranscribed_speech_gap_detected_by_coverage_map():
    # 4 segundos de áudio:
    # 0.0s - 1.0s: fala coberta por segmento
    # 1.0s - 2.5s: fala acústica não coberta (GAP de 1.5s com energia alta)
    # 2.5s - 4.0s: silêncio de fundo
    sample_rate = 16000
    total_samples = 4 * sample_rate
    audio = np.full(total_samples, 0.001, dtype=np.float32)  # Fundo ruído 0.001

    # Injetar fala acústica na lacuna (1.0s a 2.5s)
    gap_start_idx = int(1.0 * sample_rate)
    gap_end_idx = int(2.5 * sample_rate)
    audio[gap_start_idx:gap_end_idx] = 0.025  # Energia bem acima do piso (25x)

    segments = [
        TranscriptionSegment(id=1, start=0.0, end=1.0, text="最初の発言")
    ]

    gaps = SpeechCoverageMap.find_uncovered_speech_gaps(
        audio_data=audio,
        segments=segments,
        chunk_start_sec=0.0,
        noise_floor_rms=0.001,
        min_gap_duration_sec=0.40,
    )

    assert len(gaps) >= 1
    assert any(g.start_sec >= 0.9 and g.end_sec <= 2.6 for g in gaps)
    assert gaps[0].energy_rms > 0.01


# ==============================================================================
# TESTE 6: Silêncio verdadeiro com ruído não gera legenda
# ==============================================================================
def test_true_silence_noise_does_not_create_gap():
    # 3 segundos de ruído estacionário puro sem picos de energia
    audio = np.full(3 * 16000, 0.001, dtype=np.float32)

    gaps = SpeechCoverageMap.find_uncovered_speech_gaps(
        audio_data=audio,
        segments=[],
        chunk_start_sec=0.0,
        noise_floor_rms=0.001,  # Ruído estacionário igual ao piso
    )

    assert len(gaps) == 0


# ==============================================================================
# TESTE 7: Kansai-ben é preservado sem normalização destrutiva
# ==============================================================================
@pytest.mark.parametrize("kansai_phrase", [
    "ほんまにええやん",
    "わからへんわ",
    "せやな、あかんわ",
    "めっちゃおいしいやん",
])
def test_kansai_ben_markers_preserved(kansai_phrase):
    seg = TranscriptionSegment(
        id=20,
        start=1.0,
        end=3.0,
        text=kansai_phrase,
    )

    validated = JapaneseTranscriptValidator.validate_segment(seg)

    # Não deve ser rotulado como erro gramatical destrutivo
    assert JapaneseTranscriptValidator.is_natural_casual_or_dialect(kansai_phrase) is True
    assert validated.final_text == kansai_phrase


# ==============================================================================
# TESTE 8: Checkpoints antigos continuam carregando (retrocompatibilidade)
# ==============================================================================
def test_legacy_checkpoints_load_without_error(tmp_path):
    mgr = CheckpointManager(base_jobs_dir=tmp_path)
    fp = "legacy_fingerprint_123"

    job_dir = tmp_path / fp
    job_dir.mkdir(parents=True, exist_ok=True)

    # Registro no formato JSON antigo sem o campo 'origin' ou 'acoustic_score'
    legacy_record = {
        "chunk_index": 0,
        "start_sec": 0.0,
        "end_sec": 10.0,
        "segments": [{
            "id": 1,
            "start": 1.0,
            "end": 3.0,
            "text": "レガシーセグメント",
            "words": [],
            "no_speech_prob": 0.05,
            "avg_logprob": -0.2,
            "compression_ratio": 1.0,
        }]
    }

    import json
    with open(job_dir / "segments.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(legacy_record) + "\n")

    segs, last_sec = mgr.load_all_segments(fp)
    assert len(segs) == 1
    assert segs[0].text == "レガシーセグメント"
    assert segs[0].origin == "FIRST_PASS"  # Default retrocompatível
    assert segs[0].acoustic_score == 1.0


# ==============================================================================
# TESTE 9: Idiomas zh, ko, en continuam sem interferência de regras de japonês
# ==============================================================================
@pytest.mark.parametrize("lang,text", [
    ("en", "Hello, how are you? Yeah, that's fine."),
    ("zh", "你好，今天天气真好，我们一起出发吧。"),
    ("ko", "안녕하세요, 반갑습니다."),
])
def test_non_japanese_languages_unaffected(lang, text):
    seg = TranscriptionSegment(
        id=30,
        start=1.0,
        end=3.5,
        text=text,
        confidence_score=0.92,
    )

    # Validador de microsegmentos não deve aplicar heurísticas de japonês
    is_valid, _ = MicroSegmentValidator.validate(seg, language=lang)
    assert is_valid is True

    # Segmenter deve processar normalmente
    segmenter = SubtitleSegmenter(language_code=lang)
    blocks = segmenter.segment([seg])
    assert len(blocks) >= 1
    assert text in blocks[0].text or blocks[0].text in text


# ==============================================================================
# TESTE 10: Telemetria e Debug JSON registram resumo completo
# ==============================================================================
def test_debug_report_includes_execution_telemetry(tmp_path):
    segs = [
        TranscriptionSegment(id=1, start=0.0, end=2.0, text="Fala 1", origin="FIRST_PASS"),
        TranscriptionSegment(id=2, start=2.5, end=4.0, text="Fala 2", reviewed_text="Fala 2 Corrigida", origin="RETRY"),
        TranscriptionSegment(id=3, start=5.0, end=7.0, text="Fala 3 Recuperada", origin="RECOVERY"),
    ]

    dest_srt = tmp_path / "video_test.srt"
    SRTWriter.write_debug_reports(segs, dest_srt, total_duration_sec=10.0)

    report_json = tmp_path / "video_test_debug_report.json"
    assert report_json.exists()

    import json
    with open(report_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = data["summary"]
    assert summary["total_segments"] == 3
    assert summary["first_pass_count"] == 1
    assert summary["retry_count"] == 1
    assert summary["recovery_count"] == 1
    assert summary["llm_reviewed_count"] == 1
    assert summary["covered_duration_sec"] == 5.5
    assert summary["total_duration_sec"] == 10.0
