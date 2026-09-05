"""
Mecanismo de inferência ASR baseado em faster-whisper com VAD e word timestamps.
"""

from typing import Callable
import logging
import numpy as np

from core.config import CONFIG, AUDIO_CONFIG
from core.errors import TranscriptionError, HardwareError
from core.hardware import HardwareDetector, HardwareInfo
from subtitles.models import TranscriptionSegment, WordTiming

logger = logging.getLogger(__name__)


class WhisperEngine:
    """Carrega o modelo Whisper e executa transcrições de alta fidelidade."""

    def __init__(
        self,
        model_size_or_path: str = "large-v3-turbo",
        device: str | None = None,
        compute_type: str | None = None,
        cpu_threads: int | None = None,
    ):
        self.model_size_or_path = model_size_or_path
        self._model = None
        self.hardware_info: HardwareInfo = HardwareDetector.detect()

        self.device = device or self.hardware_info.device
        self.compute_type = compute_type or self.hardware_info.recommended_compute_type
        self.cpu_threads = cpu_threads or self.hardware_info.cpu_threads

    def load_model(self, progress_callback: Callable[[str], None] | None = None) -> None:
        """Carrega o modelo do disco ou faz o download inicial se necessário."""
        if self._model is not None:
            return

        from faster_whisper import WhisperModel
        from pathlib import Path

        # Verificar se o modelo já está baixado no cache local
        cache_dir = Path(CONFIG.models_cache_dir)
        is_already_cached = any(cache_dir.glob(f"*{self.model_size_or_path}*")) if cache_dir.exists() else False

        if not is_already_cached:
            if progress_callback:
                progress_callback(f"Baixando modelo '{self.model_size_or_path}' (~1.6 GB)... (Apenas na 1ª execução, aguarde)")
            logger.info(f"Modelo não encontrado no cache local. Iniciando download de ~1.6 GB do Hugging Face para {cache_dir}...")
        else:
            if progress_callback:
                progress_callback(f"Carregando modelo '{self.model_size_or_path}' ({self.device.upper()} - {self.compute_type})...")

        logger.info(f"Carregando WhisperModel: {self.model_size_or_path} em {self.device} ({self.compute_type})...")

        try:
            self._model = WhisperModel(
                model_size_or_path=self.model_size_or_path,
                device=self.device,
                device_index=0,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=str(CONFIG.models_cache_dir),
            )
            if progress_callback:
                progress_callback(f"Modelo pronto! Iniciando transcrição com {self.device.upper()}...")
            logger.info("Modelo carregado com sucesso.")
        except Exception as e:
            err_str = str(e)
            logger.warning(f"Falha ao carregar modelo em {self.device}: {err_str}")

            # Se falhar em CUDA com um compute_type específico, tentar outros compute_types suportados na GPU antes da CPU
            if self.device == "cuda":
                cuda_fallbacks = ["int8_float32", "int8", "float32"]
                loaded_on_cuda = False

                for fallback_type in cuda_fallbacks:
                    if fallback_type == self.compute_type:
                        continue
                    try:
                        logger.info(f"Tentando carregar na GPU com compute_type alternativo: {fallback_type}...")
                        self._model = WhisperModel(
                            model_size_or_path=self.model_size_or_path,
                            device="cuda",
                            device_index=0,
                            compute_type=fallback_type,
                            cpu_threads=self.cpu_threads,
                            download_root=str(CONFIG.models_cache_dir),
                        )
                        self.compute_type = fallback_type
                        loaded_on_cuda = True
                        if progress_callback:
                            progress_callback(f"Modelo carregado na GPU ({fallback_type.upper()})!")
                        logger.info(f"Modelo carregado com sucesso na GPU usando {fallback_type}.")
                        break
                    except Exception as cuda_err:
                        logger.debug(f"Falha com {fallback_type} em CUDA: {cuda_err}")

                if loaded_on_cuda:
                    return

                # Se todos os tipos em CUDA falharem, ir para CPU (int8)
                logger.info("Tentando fallback automático para CPU (int8)...")
                if progress_callback:
                    progress_callback("CUDA indisponível no momento. Alternando para processamento em CPU (int8)...")

                self.device = "cpu"
                self.compute_type = "int8"
                try:
                    self._model = WhisperModel(
                        model_size_or_path=self.model_size_or_path,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=self.cpu_threads,
                        download_root=str(CONFIG.models_cache_dir),
                    )
                    logger.info("Modelo carregado com sucesso via CPU.")
                except Exception as cpu_err:
                    raise HardwareError(
                        f"Não foi possível carregar o modelo Whisper nem na GPU nem na CPU.",
                        details=str(cpu_err)
                    )
            else:
                raise HardwareError(f"Falha ao carregar modelo Whisper: {err_str}")

    def transcribe_chunk(
        self,
        audio_data: np.ndarray,
        language: str,
        initial_prompt: str | None = None,
    ) -> list[TranscriptionSegment]:
        """
        Transcreve um array de áudio float32 a 16kHz mono.
        Força explicitamente o idioma selecionado e extrai word timestamps.
        """
        if self._model is None:
            self.load_model()

        if len(audio_data) == 0:
            return []

        # Parâmetros de VAD do Silero
        vad_parameters = {
            "threshold": AUDIO_CONFIG.vad_threshold,
            "min_silence_duration_ms": AUDIO_CONFIG.min_silence_duration_ms,
            "speech_pad_ms": AUDIO_CONFIG.speech_pad_ms,
        }

        try:
            segments_generator, info = self._model.transcribe(
                audio_data,
                language=language,
                task="transcribe",
                word_timestamps=True,
                condition_on_previous_text=False,  # Essencial para evitar alucinações em cascata
                vad_filter=True,
                vad_parameters=vad_parameters,
                beam_size=5,
                best_of=5,
                repetition_penalty=1.2,           # Penalidade anti-loop
                no_repeat_ngram_size=3,           # Previne n-gramas repetidos
                initial_prompt=initial_prompt,
            )

            result_segments: list[TranscriptionSegment] = []
            for s in segments_generator:
                words: list[WordTiming] = []
                if s.words:
                    for w in s.words:
                        words.append(WordTiming(
                            word=w.word,
                            start=float(w.start),
                            end=float(w.end),
                            probability=float(w.probability),
                        ))

                raw_seg = TranscriptionSegment(
                    id=int(s.id),
                    start=float(s.start),
                    end=float(s.end),
                    text=s.text.strip(),
                    words=words,
                    no_speech_prob=float(getattr(s, "no_speech_prob", 0.0)),
                    avg_logprob=float(getattr(s, "avg_logprob", 0.0)),
                    compression_ratio=float(getattr(s, "compression_ratio", 1.0)),
                )

                # 1. Filtro imediato de Repetição Extrema (loops tipo ららら, うぅぅ, あ〜〜)
                from transcription.repetition_detector import RepetitionDetector
                is_rep, rep_reason = RepetitionDetector.is_extreme_repetition(raw_seg.text)
                if is_rep:
                    logger.debug(f"[ASR GUARD] Segmento repetitivo descartado: '{raw_seg.text}' ({rep_reason})")
                    continue

                # 2. Filtro de Microsegmentos e taxa impossível
                from transcription.microsegment_validator import MicroSegmentValidator
                is_phys_valid, phys_reason = MicroSegmentValidator.validate(raw_seg)
                if not is_phys_valid:
                    logger.debug(f"[ASR GUARD] Microsegmento/Taxa inválida descartada: '{raw_seg.text}' ({phys_reason})")
                    continue

                # 3. SpeechGate: Verificar se o trecho contém fala linguística
                from transcription.speech_gate import SpeechGate, GateDecision
                local_start_idx = int(max(0.0, raw_seg.start) * AUDIO_CONFIG.sample_rate)
                local_end_idx = int(min(len(audio_data), raw_seg.end * AUDIO_CONFIG.sample_rate))
                audio_slice = audio_data[local_start_idx:local_end_idx] if local_end_idx > local_start_idx else None

                if SpeechGate.evaluate(raw_seg, audio_slice) == GateDecision.NON_SPEECH:
                    logger.debug(f"[ASR GUARD] Vocalização não-léxica descartada pelo SpeechGate: '{raw_seg.text}'")
                    continue

                # 4. Análise de Confiança multi-métrica
                from transcription.confidence import ConfidenceAnalyzer
                evaluated_seg = ConfidenceAnalyzer.evaluate_segment(raw_seg, language=language)
                result_segments.append(evaluated_seg)

            # Filtragem de Alucinações
            from transcription.hallucination_detector import HallucinationDetector
            filtered_segments = HallucinationDetector.filter_hallucinations(result_segments, language=language)

            # Retranscrição de Segunda Passagem (seletiva para trechos suspeitos)
            from core.config import FEATURE_FLAGS
            if FEATURE_FLAGS.use_second_pass:
                from transcription.retry_decoder import RetryDecoder
                refined_segments = RetryDecoder.refine_segments(
                    engine=self,
                    audio_chunk_data=audio_data,
                    segments=filtered_segments,
                    chunk_start_sec=0.0,
                    language=language,
                    context_prompt=initial_prompt,
                )
                return refined_segments

            return filtered_segments

        except Exception as e:
            err_msg = str(e)
            logger.warning(f"Erro durante inferência do Whisper ({self.device}): {err_msg}")

            # Se falhou na GPU durante a inferência (ex: DLL ausente ou CUDA error), tentar recuperar na CPU
            if self.device == "cuda":
                logger.info("Tentando recuperação automática com fallback para CPU...")
                try:
                    from faster_whisper import WhisperModel
                    self.device = "cpu"
                    self.compute_type = "int8"
                    self._model = WhisperModel(
                        model_size_or_path=self.model_size_or_path,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=self.cpu_threads,
                        download_root=str(CONFIG.models_cache_dir),
                    )
                    # Tentar transcrever novamente com CPU
                    return self.transcribe_chunk(audio_data, language, initial_prompt)
                except Exception as fallback_err:
                    raise TranscriptionError(f"Erro durante inferência do Whisper (GPU e CPU falharam): {fallback_err}")

            raise TranscriptionError(f"Erro durante inferência do Whisper: {e}")
