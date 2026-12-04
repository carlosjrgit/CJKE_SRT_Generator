"""
Worker assíncrono (QThread) v2 — Pipeline limpo, linear e previsível fora da UI thread:
1. FFprobe -> 2. Fingerprint + Checkpoint -> 3. Carregar ASR (Kotoba-Whisper v2.0 / Whisper) ->
4. Streaming FFmpeg (áudio cru 16kHz) -> [Opcional Demucs] -> Silero VAD v6 + ASR em tempo real ->
5. Deduplicação + Sobreposição -> 6. Segmentação MeCab -> 7. Escrita SRT -> 8. [Opcional] Tradução API Blindada.
"""

from pathlib import Path
import hashlib
import logging
import time
from PySide6.QtCore import QThread, Signal

from core.config import AUDIO_CONFIG, CONFIG, FEATURE_FLAGS, DEFAULT_MODEL_BY_LANG
from core.errors import GeradorSRTError
from media.probe import MediaAnalyzer, MediaInfo
from media.audio_extractor import AudioExtractor
from transcription.engine import WhisperEngine
from transcription.chunker import ChunkManager
from subtitles.deduplicator import SegmentDeduplicator
from subtitles.overlap_resolver import OverlapResolver
from subtitles.segmenter import SubtitleSegmenter
from subtitles.srt_writer import SRTWriter
from persistence.fingerprint import VideoFingerprint
from persistence.checkpoint_mgr import CheckpointManager
from translation.api_translator import SRTApiTranslator, TranslationConfig

logger = logging.getLogger(__name__)


def _build_translation_checkpoint_path(srt_path: Path, target_lang: str) -> Path:
    """Gera caminho determinístico de checkpoint JSONL para retomada segura da tradução SRT."""
    stat = srt_path.stat() if srt_path.exists() else None
    sig = f"{srt_path.resolve()}|{stat.st_size if stat else 0}|{target_lang}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    return CONFIG.jobs_dir / f"translation_{digest}.jsonl"


def _format_time_simple(seconds: float) -> str:
    s = int(max(0.0, seconds))
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:02d}"


class TranscriptionWorker(QThread):
    """Executa o pipeline v2 de transcrição (e tradução API opcional) em thread separada."""

    # Sinais Qt para comunicação com a interface
    stage_changed = Signal(str)
    progress_updated = Signal(float, float, float, float)  # (processed_sec, total_sec, speed, eta_sec)
    checkpoint_saved = Signal(int, float)                   # (chunk_idx, processed_sec)
    finished = Signal(dict)                                 # Resultados completos
    error_occurred = Signal(str, str)                       # (título, detalhes)
    cancelled = Signal()
    paused_status = Signal(bool)

    def __init__(
        self,
        video_path: str | Path,
        language_code: str,
        audio_track_index: int = 0,
        model_name: str | None = None,
        resume_from_checkpoint: bool = False,
        translation_config: TranslationConfig | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.video_path = Path(video_path).resolve()
        self.language_code = language_code
        self.audio_track_index = audio_track_index
        self.model_name = model_name or DEFAULT_MODEL_BY_LANG.get(language_code, "large-v3-turbo")
        self.resume_from_checkpoint = resume_from_checkpoint
        self.translation_config = translation_config

        self._is_cancelled = False
        self._is_paused = False

    def pause(self) -> None:
        """Solicita pausa segura entre chunks."""
        self._is_paused = True
        self.paused_status.emit(True)

    def resume_job(self) -> None:
        """Continua a execução de um trabalho pausado."""
        self._is_paused = False
        self.paused_status.emit(False)

    def cancel(self) -> None:
        """Solicita cancelamento imediato e seguro."""
        self._is_cancelled = True
        self._is_paused = False

    def run(self) -> None:
        """Pipeline principal v2."""
        logger.info(
            f"[PIPELINE v2] Iniciando: {self.video_path.name} "
            f"(idioma={self.language_code}, modelo={self.model_name}, "
            f"silero_vad={FEATURE_FLAGS.use_silero_vad_segmentation}, demucs={FEATURE_FLAGS.use_vocal_separation})"
        )
        start_wall_time = time.time()

        try:
            # 1. Análise de mídia via FFprobe
            self.stage_changed.emit("Analisando arquivo de mídia...")
            media_info: MediaInfo = MediaAnalyzer.analyze(self.video_path)
            total_duration = media_info.duration_sec

            if total_duration <= 0.0:
                raise GeradorSRTError("Duração do arquivo não pôde ser determinada.")

            # 2. Fingerprint instantâneo e checkpoint transacional
            self.stage_changed.emit("Verificando integridade e checkpoints...")
            fingerprint = VideoFingerprint.calculate(self.video_path, total_duration)

            checkpoint_mgr = CheckpointManager()
            start_from_sec = 0.0

            if self.resume_from_checkpoint and checkpoint_mgr.has_active_checkpoint(fingerprint):
                checkpoint_mgr.init_job(
                    fingerprint=fingerprint,
                    video_path=self.video_path,
                    language=self.language_code,
                    audio_track_index=self.audio_track_index,
                    duration_sec=total_duration,
                    resume=True,
                )
                _, start_from_sec = checkpoint_mgr.load_all_segments(fingerprint)
                logger.info(f"Retomando a partir de {start_from_sec:.1f}s")
            else:
                checkpoint_mgr.init_job(
                    fingerprint=fingerprint,
                    video_path=self.video_path,
                    language=self.language_code,
                    audio_track_index=self.audio_track_index,
                    duration_sec=total_duration,
                    resume=False,
                )

            # 3. Carregar modelo ASR (Kotoba-Whisper v2.0 ou Whisper Large-v3 / Turbo)
            short_model = self.model_name.split("/")[-1]
            self.stage_changed.emit(f"Carregando modelo ASR ({short_model})...")
            engine = WhisperEngine(model_size_or_path=self.model_name)
            engine.load_model(progress_callback=lambda msg: self.stage_changed.emit(msg))

            # 4. Planejar chunks em streaming
            chunker = ChunkManager()
            chunks = chunker.plan_chunks(total_duration, start_from_sec=start_from_sec)

            processed_audio_duration = start_from_sec
            processing_start_time = time.time()

            # 5. Loop de chunks (áudio cru 16kHz -> Silero VAD v6 -> ASR)
            for chunk in chunks:
                if self._is_cancelled:
                    logger.info("Transcrição cancelada pelo usuário.")
                    self.cancelled.emit()
                    return

                while self._is_paused and not self._is_cancelled:
                    self.stage_changed.emit("Processamento em pausa...")
                    time.sleep(0.1)

                if self._is_cancelled:
                    self.cancelled.emit()
                    return

                chunk_start_fmt = _format_time_simple(chunk.start_sec)
                chunk_end_fmt = _format_time_simple(chunk.end_sec)
                self.stage_changed.emit(f"Detectando falas (Silero VAD) {chunk_start_fmt} – {chunk_end_fmt}...")

                # Extrair áudio cru 16kHz mono em memória (sem dynaudnorm destrutivo)
                pcm_audio = AudioExtractor.extract_chunk_to_numpy(
                    video_path=self.video_path,
                    start_sec=chunk.start_sec,
                    end_sec=chunk.end_sec,
                    audio_track_index=self.audio_track_index,
                )

                if len(pcm_audio) > 0:
                    # Demucs (somente se o usuário ativou explicitamente para BGM pesado)
                    if FEATURE_FLAGS.use_vocal_separation:
                        self.stage_changed.emit(f"Isolando vozes (Demucs) {chunk_start_fmt} – {chunk_end_fmt}...")
                        from media.vocal_separator import VocalSeparator
                        pcm_audio = VocalSeparator.process_audio_chunk(
                            pcm_audio, sample_rate=AUDIO_CONFIG.sample_rate
                        )

                    last_ui_emit = [0.0]
                    chunk_len = max(0.01, chunk.end_sec - chunk.start_sec)

                    def _on_window_progress(local_sec: float, _phase: str) -> None:
                        now = time.time()
                        if (now - last_ui_emit[0]) < 0.30:
                            return
                        last_ui_emit[0] = now

                        cur_abs = min(total_duration, chunk.start_sec + min(chunk_len, max(0.0, local_sec)))
                        cur_fmt = _format_time_simple(cur_abs)
                        self.stage_changed.emit(f"Transcrevendo {chunk_start_fmt} – {chunk_end_fmt} ({cur_fmt})...")

                        elapsed_w = now - processing_start_time
                        done_in_sess = max(0.0, cur_abs - start_from_sec)
                        spd = (done_in_sess / elapsed_w) if elapsed_w > 0.5 else 0.0
                        rem = max(0.0, total_duration - cur_abs)
                        eta = (rem / spd) if spd > 0 else 0.0
                        self.progress_updated.emit(cur_abs, total_duration, spd, eta)

                    local_segments = engine.transcribe_chunk(
                        pcm_audio,
                        language=self.language_code,
                        progress_callback=_on_window_progress,
                        cancel_check=lambda: self._is_cancelled,
                    )

                    if self._is_cancelled:
                        logger.info("Transcrição cancelada durante o chunk.")
                        self.cancelled.emit()
                        return

                    abs_segments = ChunkManager.map_to_absolute_segments(local_segments, chunk.start_sec)
                else:
                    abs_segments = []

                # Salvar checkpoint transacional
                checkpoint_mgr.save_chunk_results(
                    fingerprint=fingerprint,
                    chunk_index=chunk.index,
                    start_sec=chunk.start_sec,
                    end_sec=chunk.end_sec,
                    segments=abs_segments,
                )
                self.checkpoint_saved.emit(chunk.index, chunk.end_sec)

                # Atualizar progresso oficial ao fim do chunk
                processed_audio_duration = chunk.end_sec
                elapsed_wall = time.time() - processing_start_time
                audio_processed_in_session = processed_audio_duration - start_from_sec
                speed_factor = (audio_processed_in_session / elapsed_wall) if elapsed_wall > 0 else 0.0
                remaining_audio = max(0.0, total_duration - processed_audio_duration)
                eta_sec = (remaining_audio / speed_factor) if speed_factor > 0 else 0.0
                self.progress_updated.emit(processed_audio_duration, total_duration, speed_factor, eta_sec)

            # 6. Deduplicação entre bordas de chunks e resolução de sobreposições
            self.stage_changed.emit("Consolidando e deduplicando segmentos...")
            all_segments, _ = checkpoint_mgr.load_all_segments(fingerprint)
            clean_segments = SegmentDeduplicator.deduplicate(all_segments)

            if FEATURE_FLAGS.use_overlap_resolver:
                clean_segments = OverlapResolver.resolve_overlaps(clean_segments)

            # 7. Segmentação morfológica (MeCab para japonês — sem cortar palavras ao meio)
            self.stage_changed.emit("Segmentando legendas e ajustando timestamps...")
            segmenter = SubtitleSegmenter(language_code=self.language_code)
            subtitle_blocks = segmenter.segment(clean_segments)

            # 8. Escrita atômica do SRT original e relatório de diagnóstico
            self.stage_changed.emit("Gravando arquivo SRT...")
            srt_output_path = self.video_path.with_suffix(".srt")
            final_path = SRTWriter.write(subtitle_blocks, srt_output_path, overwrite=True)

            if FEATURE_FLAGS.debug_dump_json:
                SRTWriter.write_debug_reports(clean_segments, srt_output_path, total_duration_sec=total_duration)

            # 9. Tradução SRT Blindada via API (Opcional)
            translated_srt_path: str | None = None
            translation_stats: dict | None = None
            if (
                self.translation_config is not None
                and self.translation_config.api_key.strip()
                and subtitle_blocks
                and not self._is_cancelled
            ):
                self.stage_changed.emit(
                    f"Traduzindo {len(subtitle_blocks)} legendas para {self.translation_config.target_lang} via API..."
                )
                translator = SRTApiTranslator(self.translation_config)

                def _on_tr_progress(done: int, total_b: int) -> None:
                    self.stage_changed.emit(
                        f"Traduzindo via API ({self.translation_config.target_lang}): {done}/{total_b} blocos..."
                    )

                tr_chk_path = _build_translation_checkpoint_path(
                    srt_output_path, self.translation_config.target_lang
                )
                translated_blocks, translation_stats = translator.translate_blocks(
                    subtitle_blocks,
                    progress_callback=_on_tr_progress,
                    cancel_check=lambda: self._is_cancelled,
                    checkpoint_path=tr_chk_path,
                )

                if translated_blocks and not self._is_cancelled:
                    tr_path = SRTApiTranslator.build_output_path(
                        srt_output_path, self.translation_config.target_lang
                    )
                    final_tr_path = SRTWriter.write(translated_blocks, tr_path, overwrite=True)
                    translated_srt_path = str(final_tr_path)
                    try:
                        if tr_chk_path.exists():
                            tr_chk_path.unlink()
                    except Exception:
                        pass
                    logger.info(
                        f"Legenda traduzida salva em {translated_srt_path} "
                        f"(stats={translation_stats})"
                    )

            # 10. Marcar checkpoint concluído
            checkpoint_mgr.mark_completed(fingerprint)

            total_elapsed = time.time() - start_wall_time
            logger.info(
                f"[PIPELINE v2] Concluído em {total_elapsed:.1f}s. {len(subtitle_blocks)} legendas criadas."
            )

            self.stage_changed.emit("Concluído.")
            self.progress_updated.emit(total_duration, total_duration, 0.0, 0.0)

            self.finished.emit({
                "srt_path": str(final_path),
                "translated_srt_path": translated_srt_path,
                "translation_stats": translation_stats,
                "subtitles_count": len(subtitle_blocks),
                "duration_sec": total_duration,
                "elapsed_sec": total_elapsed,
                "language": self.language_code,
                "model_name": self.model_name,
                "video_name": self.video_path.name,
            })

        except GeradorSRTError as e:
            logger.error(f"Erro no pipeline: {e}")
            self.error_occurred.emit(e.message, e.details)
        except Exception as e:
            logger.exception("Erro inesperado no worker de transcrição.")
            self.error_occurred.emit("Erro inesperado durante o processamento.", str(e))


class SRTTranslationWorker(QThread):
    """
    Traduz um arquivo .srt já existente via API blindada em thread separada,
    preservando SEMPRE o .srt original intacto e salvando <nome>.pt-BR.srt ao lado.
    """

    stage_changed = Signal(str)
    progress_updated = Signal(float, float, float, float)  # (done_blocks, total_blocks, blocks_per_sec, eta_sec)
    finished = Signal(dict)
    error_occurred = Signal(str, str)
    cancelled = Signal()

    def __init__(
        self,
        srt_path: str | Path,
        translation_config: TranslationConfig,
        parent=None,
    ):
        super().__init__(parent)
        self.srt_path = Path(srt_path).resolve()
        self.translation_config = translation_config
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    def run(self) -> None:
        start_wall = time.time()
        try:
            self.stage_changed.emit(f"Carregando legenda: {self.srt_path.name}...")
            blocks = SRTApiTranslator.load_srt_blocks(self.srt_path)
            if not blocks:
                raise GeradorSRTError(
                    "Nenhum bloco de legenda válido encontrado no arquivo SRT selecionado."
                )

            total = len(blocks)
            self.stage_changed.emit(
                f"Traduzindo {total} blocos para {self.translation_config.target_lang} via API..."
            )
            self.progress_updated.emit(0.0, float(total), 0.0, 0.0)

            translator = SRTApiTranslator(self.translation_config)

            def _on_progress(done: int, total_b: int) -> None:
                elapsed = max(0.01, time.time() - start_wall)
                rate = done / elapsed
                eta = ((total_b - done) / rate) if rate > 0 else 0.0
                self.stage_changed.emit(
                    f"Traduzindo via API ({self.translation_config.target_lang}): {done}/{total_b} blocos..."
                )
                self.progress_updated.emit(float(done), float(total_b), rate, eta)

            tr_chk_path = _build_translation_checkpoint_path(
                self.srt_path, self.translation_config.target_lang
            )
            translated_blocks, stats = translator.translate_blocks(
                blocks,
                progress_callback=_on_progress,
                cancel_check=lambda: self._is_cancelled,
                checkpoint_path=tr_chk_path,
            )

            if self._is_cancelled:
                self.cancelled.emit()
                return

            output_path = SRTApiTranslator.build_output_path(
                self.srt_path, self.translation_config.target_lang
            )
            self.stage_changed.emit(f"Gravando legenda traduzida: {output_path.name}...")
            final_tr_path = SRTWriter.write(translated_blocks, output_path, overwrite=True)

            # Remover checkpoint somente após o arquivo final estar gravado com sucesso
            try:
                if tr_chk_path.exists():
                    tr_chk_path.unlink()
            except Exception:
                pass

            elapsed = time.time() - start_wall
            logger.info(
                f"[TRADUTOR SRT] Concluído em {elapsed:.1f}s: {self.srt_path.name} -> {final_tr_path.name} (stats={stats})"
            )
            self.stage_changed.emit("Tradução concluída.")
            self.progress_updated.emit(float(total), float(total), 0.0, 0.0)

            self.finished.emit({
                "original_srt_path": str(self.srt_path),
                "translated_srt_path": str(final_tr_path),
                "subtitles_count": len(translated_blocks),
                "elapsed_sec": elapsed,
                "translation_stats": stats,
                "target_lang": self.translation_config.target_lang,
            })

        except GeradorSRTError as e:
            logger.error(f"Erro na tradução SRT: {e}")
            self.error_occurred.emit(e.message, e.details)
        except Exception as e:
            logger.exception("Erro inesperado ao traduzir SRT existente.")
            self.error_occurred.emit("Erro ao traduzir legenda via API.", str(e))
