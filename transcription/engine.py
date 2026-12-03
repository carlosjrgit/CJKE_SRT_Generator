"""
Mecanismo de inferência ASR v2 baseado em faster-whisper / CTranslate2.
Suporta nativamente Kotoba-Whisper v2.0 (especializado em japonês) e Whisper Large-v3/Turbo,
operando em cima de janelas reais de fala recortadas pelo Silero VAD v6 (ONNX).
"""

from typing import Callable
from pathlib import Path
import logging
import numpy as np

from core.config import CONFIG, AUDIO_CONFIG, DEFAULT_MODEL_BY_LANG
from core.errors import TranscriptionError, HardwareError
from core.hardware import HardwareDetector, HardwareInfo
from subtitles.models import TranscriptionSegment, WordTiming

logger = logging.getLogger(__name__)


# Prompts iniciais curtos e limpos por idioma (sem listas de hotwords que causam vazamento)
DEFAULT_INITIAL_PROMPTS: dict[str, str] = {
    "ja": "「自然な日本語の会話。句読点（、。）を含め、話し言葉や方言も正確に文字起こしします。」",
    "zh": "“你好，今天天气真好，我们一起出发吧！”",
    "ko": "\"안녕하세요, 오늘 날씨가 참 좋네요.\"",
    "en": "Hello, how are you doing today? Let's get started.",
}


class WhisperEngine:
    """
    Carrega modelos CTranslate2 (Kotoba-Whisper v2.0 / Whisper Large-v3 / Turbo)
    e executa transcrição limpa orientada por Silero VAD v6.
    """

    def __init__(
        self,
        model_size_or_path: str = DEFAULT_MODEL_BY_LANG["ja"],
        device: str | None = None,
        compute_type: str | None = None,
        cpu_threads: int | None = None,
        secondary_model_size_or_path: str | None = None,
    ):
        self.model_size_or_path = model_size_or_path
        self.secondary_model_size_or_path = secondary_model_size_or_path
        self._model = None
        self.hardware_info: HardwareInfo = HardwareDetector.detect()

        self.device = device or self.hardware_info.device
        self.compute_type = compute_type or self.hardware_info.recommended_compute_type
        self.cpu_threads = cpu_threads or self.hardware_info.cpu_threads

    @staticmethod
    def _is_model_cached(model_id: str, cache_dir: Path) -> bool:
        """Verifica se o modelo (ID curto ou repo HuggingFace 'org/repo') já está no cache local."""
        if not cache_dir.exists():
            return False
        if Path(model_id).exists():
            return True
        sanitized = model_id.replace("/", "--")
        return any(cache_dir.glob(f"*{sanitized}*")) or any(cache_dir.glob(f"*{model_id.split('/')[-1]}*"))

    def load_model(self, progress_callback: Callable[[str], None] | None = None) -> None:
        """Carrega o modelo do cache local ou faz o download automático do HuggingFace."""
        if self._model is not None:
            return

        from faster_whisper import WhisperModel

        cache_dir = Path(CONFIG.models_cache_dir)
        is_cached = self._is_model_cached(self.model_size_or_path, cache_dir)
        short_name = self.model_size_or_path.split("/")[-1]

        if not is_cached:
            if progress_callback:
                progress_callback(f"Baixando modelo '{short_name}' (~1.5 GB)... (Apenas na 1ª execução)")
            logger.info(f"Modelo '{self.model_size_or_path}' não encontrado no cache. Baixando para {cache_dir}...")
        else:
            if progress_callback:
                progress_callback(f"Carregando modelo '{short_name}' ({self.device.upper()} - {self.compute_type})...")

        logger.info(f"Carregando WhisperModel: {self.model_size_or_path} em {self.device} ({self.compute_type})...")

        try:
            self._model = WhisperModel(
                model_size_or_path=self.model_size_or_path,
                device=self.device,
                device_index=0,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=str(cache_dir),
            )
            if progress_callback:
                progress_callback(f"Modelo '{short_name}' pronto ({self.device.upper()})!")
            logger.info("Modelo carregado com sucesso.")
        except Exception as e:
            err_str = str(e)
            logger.warning(f"Falha ao carregar modelo em {self.device}: {err_str}")

            if self.device == "cuda":
                for fallback_type in ["int8_float32", "int8", "float32"]:
                    if fallback_type == self.compute_type:
                        continue
                    try:
                        logger.info(f"Tentando CUDA com compute_type alternativo: {fallback_type}...")
                        self._model = WhisperModel(
                            model_size_or_path=self.model_size_or_path,
                            device="cuda",
                            device_index=0,
                            compute_type=fallback_type,
                            cpu_threads=self.cpu_threads,
                            download_root=str(cache_dir),
                        )
                        self.compute_type = fallback_type
                        if progress_callback:
                            progress_callback(f"Modelo '{short_name}' carregado na GPU ({fallback_type.upper()})!")
                        logger.info(f"Modelo carregado na GPU com {fallback_type}.")
                        return
                    except Exception as cuda_err:
                        logger.debug(f"Falha com {fallback_type} em CUDA: {cuda_err}")

                # Fallback seguro para CPU (int8)
                logger.info("Alternando para CPU (int8)...")
                if progress_callback:
                    progress_callback("CUDA indisponível. Alternando para CPU (int8)...")
                self.device = "cpu"
                self.compute_type = "int8"
                try:
                    self._model = WhisperModel(
                        model_size_or_path=self.model_size_or_path,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=self.cpu_threads,
                        download_root=str(cache_dir),
                    )
                    logger.info("Modelo carregado com sucesso via CPU.")
                except Exception as cpu_err:
                    raise HardwareError(
                        "Não foi possível carregar o modelo ASR nem na GPU nem na CPU.",
                        details=str(cpu_err),
                    )
            else:
                raise HardwareError(f"Falha ao carregar modelo ASR: {err_str}")

    def transcribe_chunk(
        self,
        audio_data: np.ndarray,
        language: str,
        initial_prompt: str | None = None,
        acoustic_profile=None,
        hotwords: str | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[TranscriptionSegment]:
        """
        Transcreve um chunk float32 a 16kHz mono.
        No modo v2 (use_silero_vad_segmentation=True): recorta janelas reais de fala via
        Silero VAD v6 ONNX primeiro e transcreve cada janela de forma limpa e independente.
        """
        if self._model is None:
            self.load_model()

        if audio_data is None or len(audio_data) == 0:
            return []

        from core.config import FEATURE_FLAGS

        # Kotoba-Whisper v2.0 produz melhor pontuação/naturalidade com prompt mínimo ou ausente
        is_kotoba = "kotoba" in self.model_size_or_path.lower()
        if initial_prompt is not None:
            base_prompt = DEFAULT_INITIAL_PROMPTS.get(language, "")
            effective_prompt = f"{base_prompt} {initial_prompt}".strip() if base_prompt else initial_prompt
        elif is_kotoba:
            effective_prompt = None
        else:
            effective_prompt = DEFAULT_INITIAL_PROMPTS.get(language) or None

        effective_hotwords = hotwords if (hotwords and getattr(FEATURE_FLAGS, "use_hotwords", False)) else None
        use_silero = getattr(FEATURE_FLAGS, "use_silero_vad_segmentation", True)

        try:
            if use_silero:
                return self._transcribe_with_silero_vad(
                    audio_data=audio_data,
                    language=language,
                    effective_prompt=effective_prompt,
                    effective_hotwords=effective_hotwords,
                    progress_callback=progress_callback,
                    cancel_check=cancel_check,
                )
            else:
                return self._transcribe_direct(
                    audio_data=audio_data,
                    language=language,
                    effective_prompt=effective_prompt,
                    effective_hotwords=effective_hotwords,
                    progress_callback=progress_callback,
                    cancel_check=cancel_check,
                )
        except Exception as e:
            err_msg = str(e)
            logger.warning(f"Erro durante inferência ASR ({self.device}): {err_msg}")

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
                    return self.transcribe_chunk(
                        audio_data,
                        language,
                        initial_prompt=initial_prompt,
                        progress_callback=progress_callback,
                        cancel_check=cancel_check,
                    )
                except Exception as fallback_err:
                    raise TranscriptionError(f"Erro durante inferência ASR (GPU e CPU falharam): {fallback_err}")

            raise TranscriptionError(f"Erro durante inferência ASR: {e}")

    def _supports_safe_word_timestamps(self) -> bool:
        """
        Kotoba-Whisper v2.0 (destilado com apenas 2 camadas de decoder) possui alignment_heads
        herdados do large-v3 (camadas 7..25) no config.json oficial do HuggingFace, o que causa
        Access Violation (0xC0000005) dentro do ctranslate2.dll quando word_timestamps=True.
        """
        if "kotoba" in self.model_size_or_path.lower():
            return False
        return True

    def _run_model_transcribe(
        self,
        audio_slice: np.ndarray,
        language: str,
        effective_prompt: str | None,
        effective_hotwords: str | None,
        vad_filter: bool = False,
    ):
        """Executa self._model.transcribe de forma segura para Kotoba-Whisper e Whisper padrão."""
        use_wt = self._supports_safe_word_timestamps()
        kwargs = {
            "language": language,
            "task": "transcribe",
            "word_timestamps": use_wt,
            "condition_on_previous_text": False,
            "vad_filter": vad_filter,
            "beam_size": 5,
            "best_of": 5,
            "temperature": [0.0, 0.2, 0.4],
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
            "hallucination_silence_threshold": 0.8 if use_wt else None,
            "initial_prompt": effective_prompt,
        }
        if effective_hotwords:
            kwargs["hotwords"] = effective_hotwords

        try:
            return self._model.transcribe(audio_slice, **kwargs)
        except Exception as wt_err:
            if use_wt and ("alignment" in str(wt_err).lower() or "word_timestamps" in str(wt_err).lower()):
                logger.warning(f"Modelo não suporta word_timestamps ({wt_err}); reexecutando sem word_timestamps.")
                kwargs["word_timestamps"] = False
                kwargs["hallucination_silence_threshold"] = None
                return self._model.transcribe(audio_slice, **kwargs)
            raise

    def _transcribe_with_silero_vad(
        self,
        audio_data: np.ndarray,
        language: str,
        effective_prompt: str | None,
        effective_hotwords: str | None,
        progress_callback: Callable[[float, str], None] | None,
        cancel_check: Callable[[], bool] | None,
    ) -> list[TranscriptionSegment]:
        """Fluxo principal v2: Silero VAD v6 recorta janelas reais -> ASR transcreve cada janela limpa."""
        from transcription.vad_segmenter import SileroVADSegmenter

        windows = SileroVADSegmenter.extract_speech_windows(audio_data, sample_rate=AUDIO_CONFIG.sample_rate)
        if not windows:
            return []

        result_segments: list[TranscriptionSegment] = []
        next_seg_id = 1

        for win in windows:
            if cancel_check and cancel_check():
                logger.info("Cancelamento detectado entre janelas Silero VAD.")
                break

            win_audio = audio_data[win.start_sample : win.end_sample]
            if len(win_audio) < int(0.10 * AUDIO_CONFIG.sample_rate):
                continue

            segments_gen, _ = self._run_model_transcribe(
                audio_slice=win_audio,
                language=language,
                effective_prompt=effective_prompt,
                effective_hotwords=effective_hotwords,
                vad_filter=False,  # Já segmentado pelo Silero VAD v6
            )

            for s in segments_gen:
                if cancel_check and cancel_check():
                    break

                raw_seg = self._build_and_filter_segment(
                    s=s,
                    seg_id=next_seg_id,
                    time_offset_sec=win.start_sec,
                    max_end_sec=win.end_sec,
                    language=language,
                )
                if raw_seg is not None:
                    result_segments.append(raw_seg)
                    next_seg_id += 1

            if progress_callback:
                try:
                    progress_callback(win.end_sec, "transcribing")
                except Exception:
                    pass

        return result_segments

    def _transcribe_direct(
        self,
        audio_data: np.ndarray,
        language: str,
        effective_prompt: str | None,
        effective_hotwords: str | None,
        progress_callback: Callable[[float, str], None] | None,
        cancel_check: Callable[[], bool] | None,
    ) -> list[TranscriptionSegment]:
        """Fallback direto sem pré-segmentação externa (compatibilidade e testes)."""
        chunk_dur = len(audio_data) / AUDIO_CONFIG.sample_rate
        segments_gen, _ = self._run_model_transcribe(
            audio_slice=audio_data,
            language=language,
            effective_prompt=effective_prompt,
            effective_hotwords=effective_hotwords,
            vad_filter=False,
        )

        result_segments: list[TranscriptionSegment] = []
        next_seg_id = 1
        for s in segments_gen:
            if cancel_check and cancel_check():
                break
            if progress_callback:
                try:
                    progress_callback(min(chunk_dur, float(s.end)), "transcribing")
                except Exception:
                    pass
            raw_seg = self._build_and_filter_segment(
                s=s,
                seg_id=next_seg_id,
                time_offset_sec=0.0,
                max_end_sec=chunk_dur,
                language=language,
            )
            if raw_seg is not None:
                result_segments.append(raw_seg)
                next_seg_id += 1

        return result_segments

    @staticmethod
    def _build_and_filter_segment(
        s,
        seg_id: int,
        time_offset_sec: float,
        max_end_sec: float,
        language: str,
    ) -> TranscriptionSegment | None:
        """Converte segmento do faster-whisper e aplica filtros objetivos e limpos (sem heurísticas agressivas)."""
        from core.config import FEATURE_FLAGS
        from transcription.repetition_detector import RepetitionDetector
        from transcription.microsegment_validator import MicroSegmentValidator
        from transcription.hallucination_detector import HallucinationDetector
        from transcription.confidence import ConfidenceAnalyzer

        text = (s.text or "").strip()
        if not text:
            return None

        words: list[WordTiming] = []
        if getattr(s, "words", None):
            for w in s.words:
                words.append(WordTiming(
                    word=w.word,
                    start=min(max_end_sec, time_offset_sec + float(w.start)),
                    end=min(max_end_sec, time_offset_sec + float(w.end)),
                    probability=float(w.probability),
                ))

        seg_start = words[0].start if words else min(max_end_sec, time_offset_sec + float(s.start))
        seg_end = words[-1].end if words else min(max_end_sec, time_offset_sec + float(s.end))
        if seg_end <= seg_start:
            seg_end = min(max_end_sec, seg_start + max(0.05, float(s.end) - float(s.start)))

        seg = TranscriptionSegment(
            id=seg_id,
            start=seg_start,
            end=seg_end,
            text=text,
            words=words,
            no_speech_prob=float(getattr(s, "no_speech_prob", 0.0)),
            avg_logprob=float(getattr(s, "avg_logprob", 0.0)),
            compression_ratio=float(getattr(s, "compression_ratio", 1.0)),
            origin="FIRST_PASS",
        )

        # 1. Silêncio/ruído real confirmado pelo próprio modelo (agora confiável sem dynaudnorm!)
        if seg.no_speech_prob > 0.78 and seg.avg_logprob < -0.95:
            logger.debug(f"[ASR v2] Descartado por no_speech real ({seg.no_speech_prob:.2f}, lp={seg.avg_logprob:.2f}): '{text}'")
            return None

        # 2. Loops degenerados reais do Whisper (preserva repetições enfáticas legítimas 2-4x)
        if FEATURE_FLAGS.use_repetition_guard:
            is_rep, rep_reason = RepetitionDetector.is_extreme_repetition(text)
            if is_rep:
                logger.debug(f"[ASR v2] Repetição degenerada descartada: '{text}' ({rep_reason})")
                return None

        # 3. Vocalizações puramente não-léxicas em japonês (gemidos/suspiros puros sem fala fundida)
        if language == "ja" and not FEATURE_FLAGS.include_non_lexical_vocalizations:
            from japanese.jav_profile import is_pure_non_lexical_vocalization
            if is_pure_non_lexical_vocalization(text):
                logger.debug(f"[ASR v2] Vocalização não-léxica pura descartada: '{text}'")
                return None

        # 4. Alucinações clássicas (YouTube, créditos, tags [音楽], anúncios distantes)
        if HallucinationDetector.is_hallucination(seg, language=language):
            return None

        # 5. Confiança composta e validação física de microsegmento
        seg = ConfidenceAnalyzer.evaluate_segment(seg, language=language)

        if FEATURE_FLAGS.use_microsegment_guard:
            is_valid, _ = MicroSegmentValidator.validate(seg, language=language)
            if not is_valid:
                return None

        return seg
