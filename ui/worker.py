"""
Worker assíncrono (QThread) para orquestração de todo o pipeline de ASR fora da UI thread.
Garante interface 100% responsiva, cancelamento seguro, pausa e persistência contínua.
"""

from pathlib import Path
import logging
import time
from PySide6.QtCore import QThread, Signal

from core.errors import GeradorSRTError
from media.probe import MediaAnalyzer, MediaInfo
from media.audio_extractor import AudioExtractor
from transcription.engine import WhisperEngine
from transcription.chunker import ChunkManager
from subtitles.deduplicator import SegmentDeduplicator
from subtitles.segmenter import SubtitleSegmenter
from subtitles.srt_writer import SRTWriter
from subtitles.models import format_srt_timestamp
from persistence.fingerprint import VideoFingerprint
from persistence.checkpoint_mgr import CheckpointManager

logger = logging.getLogger(__name__)


def _format_time_simple(seconds: float) -> str:
    s = int(max(0.0, seconds))
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:02d}"


class TranscriptionWorker(QThread):
    """Executa a análise de mídia, decodificação em chunks, transcrição e escrita SRT em thread separada."""

    # Sinais Qt para comunicação com a interface
    stage_changed = Signal(str)
    progress_updated = Signal(float, float, float, float)  # (processed_sec, total_sec, speed, eta_sec)
    checkpoint_saved = Signal(int, float)  # (chunk_idx, processed_sec)
    finished = Signal(dict)  # Resultados completos
    error_occurred = Signal(str, str)  # (título, detalhes)
    cancelled = Signal()
    paused_status = Signal(bool)  # True quando pausado, False quando despausado

    def __init__(
        self,
        video_path: str | Path,
        language_code: str,
        audio_track_index: int = 0,
        model_name: str = "large-v3-turbo",
        resume_from_checkpoint: bool = False,
        content_profile: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.video_path = Path(video_path).resolve()
        self.language_code = language_code
        self.audio_track_index = audio_track_index
        self.model_name = model_name
        self.resume_from_checkpoint = resume_from_checkpoint
        self.content_profile = content_profile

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
        """Pipeline principal de execução."""
        from core.config import FEATURE_FLAGS
        if self.content_profile:
            FEATURE_FLAGS.content_profile = self.content_profile

        logger.info(
            f"Iniciando worker de transcrição para: {self.video_path.name} "
            f"(idioma={self.language_code}, perfil={FEATURE_FLAGS.content_profile})"
        )
        start_wall_time = time.time()

        try:
            # 1. Análise inicial de mídia
            self.stage_changed.emit("Analisando arquivo de vídeo...")
            media_info: MediaInfo = MediaAnalyzer.analyze(self.video_path)
            total_duration = media_info.duration_sec

            if total_duration <= 0.0:
                raise GeradorSRTError("Duração do vídeo não pôde ser determinada.")

            # 1b. Perfil acústico adaptativo (noise floor, dynamic range, calibração do VAD)
            from core.config import FEATURE_FLAGS
            acoustic_profile = None
            if FEATURE_FLAGS.use_adaptive_audio_profile:
                self.stage_changed.emit("Analisando perfil acústico e piso de ruído...")
                from media.acoustic_profile import AcousticProfileAnalyzer
                acoustic_profile = AcousticProfileAnalyzer.analyze_file_sampled(
                    video_path=self.video_path,
                    total_duration_sec=total_duration,
                    audio_track_index=self.audio_track_index,
                )

            # 2. Fingerprint instantâneo
            self.stage_changed.emit("Verificando integridade e checkpoints...")
            fingerprint = VideoFingerprint.calculate(self.video_path, total_duration)

            # 3. Gerenciamento de checkpoint
            checkpoint_mgr = CheckpointManager()
            start_from_sec = 0.0

            if self.resume_from_checkpoint and checkpoint_mgr.has_active_checkpoint(fingerprint):
                checkpoint_mgr.init_job(
                    fingerprint=fingerprint,
                    video_path=self.video_path,
                    language=self.language_code,
                    audio_track_index=self.audio_track_index,
                    duration_sec=total_duration,
                    resume=True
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
                    resume=False
                )

            # 4. Carregar modelo Whisper
            effective_model = self.model_name
            from core.config import FEATURE_FLAGS
            if getattr(FEATURE_FLAGS, "quality_preset", "balanced") == "max_precision":
                effective_model = "large-v3"

            self.stage_changed.emit(f"Carregando modelo ASR ({effective_model})...")
            engine = WhisperEngine(model_size_or_path=effective_model)
            engine.load_model(progress_callback=lambda msg: self.stage_changed.emit(msg))

            # 5. Planejar chunks
            chunker = ChunkManager()
            chunks = chunker.plan_chunks(total_duration, start_from_sec=start_from_sec)

            processed_audio_duration = start_from_sec
            processing_start_time = time.time()

            # 6. Loop de processamento de chunks
            for i, chunk in enumerate(chunks):
                # Verificar cancelamento
                if self._is_cancelled:
                    logger.info("Transcrição cancelada pelo usuário.")
                    self.cancelled.emit()
                    return

                # Tratar pausa
                while self._is_paused and not self._is_cancelled:
                    self.stage_changed.emit("Processamento em pausa...")
                    time.sleep(0.1)

                if self._is_cancelled:
                    self.cancelled.emit()
                    return

                # Formatar tempo do chunk para status
                chunk_start_fmt = _format_time_simple(chunk.start_sec)
                chunk_end_fmt = _format_time_simple(chunk.end_sec)
                self.stage_changed.emit(f"Transcrevendo trecho {chunk_start_fmt} – {chunk_end_fmt}...")

                # Extrair PCM do chunk em memória
                pcm_audio = AudioExtractor.extract_chunk_to_numpy(
                    video_path=self.video_path,
                    start_sec=chunk.start_sec,
                    end_sec=chunk.end_sec,
                    audio_track_index=self.audio_track_index,
                )

                # Se houver áudio no chunk, aplicar isolamento/realce vocal se configurado e transcrever
                if len(pcm_audio) > 0:
                    from media.vocal_separator import VocalSeparator
                    from core.config import AUDIO_CONFIG
                    pcm_audio = VocalSeparator.process_audio_chunk(pcm_audio, sample_rate=AUDIO_CONFIG.sample_rate)

                    last_ui_emit = [0.0]
                    chunk_len = max(0.01, chunk.end_sec - chunk.start_sec)

                    def _on_chunk_progress(local_sec: float, phase: str) -> None:
                        now = time.time()
                        if phase == "transcribing" and (now - last_ui_emit[0]) < 0.35:
                            return
                        last_ui_emit[0] = now

                        # 1ª passagem avança até 88% do chunk; retry = 93%; recovery = 97%
                        if phase == "transcribing":
                            frac = min(1.0, max(0.0, local_sec / chunk_len)) * 0.88
                            cur_fmt = _format_time_simple(chunk.start_sec + local_sec)
                            self.stage_changed.emit(f"Transcrevendo trecho {chunk_start_fmt} – {chunk_end_fmt} ({cur_fmt})...")
                        elif phase == "retrying":
                            frac = 0.93
                            self.stage_changed.emit(f"Refinando trechos suspeitos ({chunk_start_fmt} – {chunk_end_fmt})...")
                        else:
                            frac = 0.97
                            self.stage_changed.emit(f"Recuperando falas sutis ({chunk_start_fmt} – {chunk_end_fmt})...")

                        cur_abs = min(total_duration, chunk.start_sec + (frac * chunk_len))
                        elapsed_w = now - processing_start_time
                        done_in_sess = max(0.0, cur_abs - start_from_sec)
                        spd = (done_in_sess / elapsed_w) if elapsed_w > 0.5 else 0.0
                        rem = max(0.0, total_duration - cur_abs)
                        eta = (rem / spd) if spd > 0 else 0.0
                        self.progress_updated.emit(cur_abs, total_duration, spd, eta)

                    local_segments = engine.transcribe_chunk(
                        pcm_audio,
                        language=self.language_code,
                        acoustic_profile=acoustic_profile,
                        progress_callback=_on_chunk_progress,
                        cancel_check=lambda: self._is_cancelled,
                    )
                    if self._is_cancelled:
                        logger.info("Transcrição cancelada pelo usuário durante o chunk.")
                        self.cancelled.emit()
                        return
                    # Mapear para timestamps absolutos preservando todos os metadados
                    abs_segments = ChunkManager.map_to_absolute_segments(local_segments, chunk.start_sec)
                else:
                    abs_segments = []

                # Salvar no checkpoint JSONL
                checkpoint_mgr.save_chunk_results(
                    fingerprint=fingerprint,
                    chunk_index=chunk.index,
                    start_sec=chunk.start_sec,
                    end_sec=chunk.end_sec,
                    segments=abs_segments,
                )
                self.checkpoint_saved.emit(chunk.index, chunk.end_sec)

                # Atualizar progresso e estimativas de tempo
                processed_audio_duration = chunk.end_sec
                elapsed_wall = time.time() - processing_start_time
                audio_processed_in_session = processed_audio_duration - start_from_sec

                speed_factor = (audio_processed_in_session / elapsed_wall) if elapsed_wall > 0 else 0.0
                remaining_audio = max(0.0, total_duration - processed_audio_duration)
                eta_sec = (remaining_audio / speed_factor) if speed_factor > 0 else 0.0

                self.progress_updated.emit(processed_audio_duration, total_duration, speed_factor, eta_sec)

            # 7. Deduplicação de Chunks
            self.stage_changed.emit("Deduplicando segmentos de áudio...")
            all_segments, _ = checkpoint_mgr.load_all_segments(fingerprint)
            deduped_segments = SegmentDeduplicator.deduplicate(all_segments)

            # 8. Validação Morfológica e Linguística do Japonês (fugashi / MeCab)
            from core.config import FEATURE_FLAGS
            if FEATURE_FLAGS.use_japanese_validation and self.language_code == "ja":
                self.stage_changed.emit("Analisando morfologia e estrutura linguística japonesa...")
                from japanese.validator import JapaneseTranscriptValidator
                deduped_segments = JapaneseTranscriptValidator.validate_all(deduped_segments)

            # 9. Revisão Contextual por LLM Local (Ollama / Qwen)
            if FEATURE_FLAGS.use_local_llm and self.language_code == "ja":
                from context.local_llm import OllamaProvider
                from context.context_manager import ContextManager

                ollama = OllamaProvider(
                    base_url=FEATURE_FLAGS.ollama_url,
                    preferred_model=FEATURE_FLAGS.ollama_model
                )
                if ollama.is_available():
                    self.stage_changed.emit("Revisando contexto de trechos suspeitos com IA local (Ollama)...")
                    ctx_mgr = ContextManager(window_size=5)
                    suspicious_indices = [idx for idx, s in enumerate(deduped_segments) if s.is_suspicious]

                    if suspicious_indices:
                        logger.info(f"Enviando {len(suspicious_indices)} segmentos suspeitos para revisão contextual no Ollama.")
                        for count, idx in enumerate(suspicious_indices, 1):
                            if self._is_cancelled:
                                self.cancelled.emit()
                                return
                            prev_segs, target, next_segs = ctx_mgr.get_sliding_window(deduped_segments, idx)
                            prompt = ctx_mgr.format_context_prompt(prev_segs, target, next_segs)
                            result = ollama.review_segment(target, prompt, state=ctx_mgr.state)
                            if result.status == "REPLACE" and result.corrected != target.text:
                                target.reviewed_text = result.corrected
                            ctx_mgr.state.update_from_text(target.final_text)

            # 10. Resolução de Sobreposições e Deduplicação Temporal de Bordas
            from core.config import FEATURE_FLAGS
            if FEATURE_FLAGS.use_overlap_resolver:
                from subtitles.overlap_resolver import OverlapResolver
                deduped_segments = OverlapResolver.resolve_overlaps(deduped_segments)

            # 11. Diarização e Alinhamento Fonético Opcionais
            if FEATURE_FLAGS.use_diarization:
                from alignment.diarizer import OptionalDiarizer
                deduped_segments = OptionalDiarizer.assign_speakers(deduped_segments)

            if FEATURE_FLAGS.use_whisperx:
                from alignment.word_aligner import OptionalWordAligner
                deduped_segments = OptionalWordAligner.align_words(deduped_segments, language=self.language_code)

            # 12. Sanity Check Final: Filtrar qualquer repetição ou microsegmento residual
            from transcription.repetition_detector import RepetitionDetector
            from transcription.microsegment_validator import MicroSegmentValidator

            final_clean_segments = []
            for seg in deduped_segments:
                txt = seg.final_text.strip()
                if not txt:
                    continue
                is_rep, _ = RepetitionDetector.is_extreme_repetition(txt)
                if is_rep:
                    continue
                is_valid_phys, _ = MicroSegmentValidator.validate(seg, language=self.language_code)
                if not is_valid_phys:
                    continue
                final_clean_segments.append(seg)

            # 13. Segmentação inteligente e formatação do SRT
            self.stage_changed.emit("Formatando blocos e sincronizando legendas...")
            segmenter = SubtitleSegmenter(language_code=self.language_code)
            subtitle_blocks = segmenter.segment(final_clean_segments)

            # 14. Escrita atômica do SRT e Dumps de Depuração
            self.stage_changed.emit("Validando e gravando arquivo SRT...")
            srt_output_path = self.video_path.with_suffix(".srt")
            final_path = SRTWriter.write(subtitle_blocks, srt_output_path, overwrite=True)

            if FEATURE_FLAGS.debug_dump_json:
                SRTWriter.write_debug_reports(final_clean_segments, srt_output_path, total_duration_sec=total_duration)

            # 15. Marcar checkpoint como concluído
            checkpoint_mgr.mark_completed(fingerprint)

            total_elapsed = time.time() - start_wall_time
            logger.info(f"Transcrição concluída em {total_elapsed:.1f}s. {len(subtitle_blocks)} legendas criadas.")

            self.stage_changed.emit("Concluído.")
            self.progress_updated.emit(total_duration, total_duration, 0.0, 0.0)

            # Emitir resumo final
            self.finished.emit({
                "srt_path": str(final_path),
                "subtitles_count": len(subtitle_blocks),
                "duration_sec": total_duration,
                "elapsed_sec": total_elapsed,
                "language": self.language_code,
                "video_name": self.video_path.name,
            })

        except GeradorSRTError as e:
            logger.error(f"Erro no pipeline: {e}")
            self.error_occurred.emit(e.message, e.details)
        except Exception as e:
            logger.exception("Erro inesperado no worker de transcrição.")
            self.error_occurred.emit("Erro inesperado durante o processamento.", str(e))
