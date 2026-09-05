"""
Testes de gerenciamento de checkpoints e persistência incremental JSONL.
"""

from pathlib import Path
import pytest
from persistence.checkpoint_mgr import CheckpointManager
from subtitles.models import TranscriptionSegment, WordTiming


def test_checkpoint_lifecycle(tmp_path: Path):
    mgr = CheckpointManager(base_jobs_dir=tmp_path)
    fp = "abc123testfingerprint"

    # 1. Inicializar trabalho
    mgr.init_job(
        fingerprint=fp,
        video_path=tmp_path / "movie.mkv",
        language="ja",
        audio_track_index=0,
        duration_sec=600.0,
        resume=False
    )

    # 2. Salvar Chunk 0 (0s - 240s)
    words0 = [WordTiming(word="こんにちは", start=10.0, end=11.0)]
    seg0 = TranscriptionSegment(id=1, start=10.0, end=11.0, text="こんにちは", words=words0)
    mgr.save_chunk_results(fp, chunk_index=0, start_sec=0.0, end_sec=240.0, segments=[seg0])

    assert mgr.has_active_checkpoint(fp) is True
    summary = mgr.get_checkpoint_summary(fp)
    assert summary is not None
    assert summary["processed_seconds"] == 240.0
    assert summary["percent"] == 40.0

    # 3. Salvar Chunk 1 (238s - 480s)
    words1 = [WordTiming(word="さようなら", start=300.0, end=301.0)]
    seg1 = TranscriptionSegment(id=2, start=300.0, end=301.0, text="さようなら", words=words1)
    mgr.save_chunk_results(fp, chunk_index=1, start_sec=238.0, end_sec=480.0, segments=[seg1])

    # 4. Carregar todos os segmentos
    loaded_segs, last_sec = mgr.load_all_segments(fp)
    assert len(loaded_segs) == 2
    assert last_sec == 480.0
    assert loaded_segs[0].text == "こんにちは"
    assert loaded_segs[1].text == "さようなら"

    # 5. Marcar como concluído
    mgr.mark_completed(fp)
    # Após concluído, has_active_checkpoint deve ser False
    assert mgr.has_active_checkpoint(fp) is False

    # 6. Excluir job
    mgr.delete_job(fp)
    assert (tmp_path / fp).exists() is False
