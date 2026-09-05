"""
Gerenciador transacional de checkpoints com formato JSONL (JSON Lines).
Garante persistência incremental contínua e recuperação instantânea em caso de falha ou reinicialização.
"""

from pathlib import Path
from typing import Sequence
import datetime
import json
import logging
import shutil

from core.config import CONFIG
from core.errors import CheckpointCorruptedError
from subtitles.models import TranscriptionSegment

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Gerencia estados e recuperação de trabalhos de transcrição."""

    def __init__(self, base_jobs_dir: Path | None = None):
        self.jobs_dir = base_jobs_dir or CONFIG.jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def _get_job_dir(self, fingerprint: str) -> Path:
        job_dir = self.jobs_dir / fingerprint
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def has_active_checkpoint(self, fingerprint: str) -> bool:
        """Verifica se existe um checkpoint incompleto e válido para este vídeo."""
        job_dir = self.jobs_dir / fingerprint
        meta_file = job_dir / "meta.json"
        segments_file = job_dir / "segments.jsonl"

        if not meta_file.is_file() or not segments_file.is_file():
            return False

        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return meta.get("status") == "in_progress" and segments_file.stat().st_size > 0
        except Exception:
            return False

    def get_checkpoint_summary(self, fingerprint: str) -> dict | None:
        """Retorna resumo do progresso salvo no checkpoint."""
        job_dir = self.jobs_dir / fingerprint
        meta_file = job_dir / "meta.json"
        segments_file = job_dir / "segments.jsonl"

        if not meta_file.is_file():
            return None

        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)

            processed_seconds = float(meta.get("processed_seconds", 0.0))
            duration_sec = float(meta.get("duration_sec", 1.0))
            percent = min(100.0, (processed_seconds / duration_sec) * 100.0) if duration_sec > 0 else 0.0

            return {
                "fingerprint": fingerprint,
                "video_path": meta.get("video_path", ""),
                "language": meta.get("language", ""),
                "audio_track_index": meta.get("audio_track_index", 0),
                "duration_sec": duration_sec,
                "processed_seconds": processed_seconds,
                "percent": percent,
                "updated_at": meta.get("updated_at", ""),
            }
        except Exception as e:
            logger.warning(f"Erro ao ler resumo de checkpoint {fingerprint}: {e}")
            return None

    def init_job(
        self,
        fingerprint: str,
        video_path: str | Path,
        language: str,
        audio_track_index: int,
        duration_sec: float,
        resume: bool = False
    ) -> None:
        """Inicializa ou prepara o diretório de checkpoint para uma nova sessão."""
        job_dir = self._get_job_dir(fingerprint)
        meta_file = job_dir / "meta.json"
        segments_file = job_dir / "segments.jsonl"

        if not resume:
            # Se for recomeçar do zero, limpar arquivos anteriores
            if segments_file.exists():
                segments_file.unlink()

            meta = {
                "fingerprint": fingerprint,
                "video_path": str(Path(video_path).resolve()),
                "language": language,
                "audio_track_index": audio_track_index,
                "duration_sec": duration_sec,
                "processed_seconds": 0.0,
                "chunks_completed": 0,
                "status": "in_progress",
                "created_at": datetime.datetime.now().isoformat(),
                "updated_at": datetime.datetime.now().isoformat(),
            }
            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
            logger.info(f"Novo job iniciado para {fingerprint}")
        else:
            logger.info(f"Retomando job existente para {fingerprint}")

    def save_chunk_results(
        self,
        fingerprint: str,
        chunk_index: int,
        start_sec: float,
        end_sec: float,
        segments: Sequence[TranscriptionSegment],
    ) -> None:
        """Grava os segmentos de um chunk processado no arquivo JSONL de forma incremental."""
        job_dir = self._get_job_dir(fingerprint)
        segments_file = job_dir / "segments.jsonl"
        meta_file = job_dir / "meta.json"

        # 1. Append atômico de uma linha JSON no arquivo segments.jsonl
        record = {
            "chunk_index": chunk_index,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "segments": [s.to_dict() for s in segments],
        }

        with open(segments_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # 2. Atualizar metadados
        try:
            meta = {}
            if meta_file.is_file():
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)

            meta["processed_seconds"] = end_sec
            meta["chunks_completed"] = chunk_index + 1
            meta["updated_at"] = datetime.datetime.now().isoformat()

            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Erro ao atualizar metadados do checkpoint: {e}")

        logger.debug(f"Checkpoint atualizado: chunk {chunk_index} salvo até {end_sec:.1f}s.")

    def load_all_segments(self, fingerprint: str) -> tuple[list[TranscriptionSegment], float]:
        """Carrega todos os segmentos salvos até o momento e o último segundo processado."""
        job_dir = self.jobs_dir / fingerprint
        segments_file = job_dir / "segments.jsonl"
        meta_file = job_dir / "meta.json"

        all_segments: list[TranscriptionSegment] = []
        last_processed_sec = 0.0

        if not segments_file.is_file():
            return [], 0.0

        try:
            with open(segments_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    end_sec = float(data.get("end_sec", 0.0))
                    if end_sec > last_processed_sec:
                        last_processed_sec = end_sec

                    for s_dict in data.get("segments", []):
                        all_segments.append(TranscriptionSegment.from_dict(s_dict))

            # Ordenar segmentos carregados
            all_segments.sort(key=lambda s: s.start)
            logger.info(f"Carregados {len(all_segments)} segmentos do checkpoint até {last_processed_sec:.1f}s.")
            return all_segments, last_processed_sec

        except Exception as e:
            raise CheckpointCorruptedError(
                f"Falha ao ler dados do checkpoint para {fingerprint}.",
                details=str(e)
            )

    def mark_completed(self, fingerprint: str) -> None:
        """Marca o trabalho como concluído nos metadados."""
        job_dir = self.jobs_dir / fingerprint
        meta_file = job_dir / "meta.json"
        if meta_file.is_file():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta["status"] = "completed"
                meta["completed_at"] = datetime.datetime.now().isoformat()
                with open(meta_file, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)
            except Exception as e:
                logger.debug(f"Erro ao marcar meta como concluído: {e}")

    def delete_job(self, fingerprint: str) -> None:
        """Exclui o diretório de checkpoint do disco."""
        job_dir = self.jobs_dir / fingerprint
        if job_dir.exists():
            try:
                shutil.rmtree(job_dir)
                logger.info(f"Diretório de checkpoint {fingerprint} removido.")
            except Exception as e:
                logger.warning(f"Não foi possível remover {job_dir}: {e}")
