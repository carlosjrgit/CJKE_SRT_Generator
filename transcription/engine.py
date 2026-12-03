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


# Prompts iniciais orientadores para condicionar Whisper a pontuação e fala natural
from japanese.jav_profile import JAV_INITIAL_PROMPT, JAV_HOTWORDS

GENERAL_JA_INITIAL_PROMPT = "「会話の文字起こしです。句読点（、。）を適切に含め、自然な話し言葉や方言、囁き声や感情的な声も正確に記録します。」"

DEFAULT_INITIAL_PROMPTS: dict[str, str] = {
    "ja": JAV_INITIAL_PROMPT,
    "zh": "“你好，今天天气真好，我们一起出发吧！”",
    "ko": "\"안녕하세요, 오늘 날씨가 참 좋네요.\"",
    "en": "Hello, how are you doing today? Let's get started.",
}


class WhisperEngine:
    """Carrega o modelo Whisper e executa transcrições de alta fidelidade."""

    def __init__(
        self,
        model_size_or_path: str = "large-v3-turbo",
        device: str | None = None,
        compute_type: str | None = None,
        cpu_threads: int | None = None,
        secondary_model_size_or_path: str | None = None,
    ):
        self.model_size_or_path = model_size_or_path
        self.secondary_model_size_or_path = secondary_model_size_or_path
        self._model = None
        self._secondary_model = None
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
        acoustic_profile=None,
        hotwords: str | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[TranscriptionSegment]:
        """
        Transcreve um array de áudio float32 a 16kHz mono.
        Força explicitamente o idioma selecionado, extrai word timestamps e aplica VAD adaptativo.
        """
        if self._model is None:
            self.load_model()

        if len(audio_data) == 0:
            return []

        from core.config import FEATURE_FLAGS, AUDIO_CONFIG
        from subtitles.models import ConfidenceLevel

        # Parâmetros de VAD Adaptativo baseados no perfil acústico (apenas se use_vad estiver ativo)
        use_vad = getattr(FEATURE_FLAGS, "use_vad", False)
        if FEATURE_FLAGS.use_adaptive_vad and acoustic_profile is not None:
            vad_thresh = acoustic_profile.suggested_vad_threshold
            speech_pad = acoustic_profile.suggested_speech_pad_ms
        else:
            vad_thresh = AUDIO_CONFIG.vad_threshold
            speech_pad = AUDIO_CONFIG.speech_pad_ms

        vad_parameters = {
            "threshold": max(0.12, min(0.30, vad_thresh)),
            "min_silence_duration_ms": AUDIO_CONFIG.min_silence_duration_ms,
            "speech_pad_ms": max(450, speech_pad),
        }

        # Compor prompt inicial orientador e hotwords (calibrados para perfil JAV quando ativo)
        is_jav = (language == "ja" and getattr(FEATURE_FLAGS, "is_jav_profile", False))
        if is_jav:
            base_prompt = DEFAULT_INITIAL_PROMPTS["ja"]
            effective_hotwords = hotwords if hotwords is not None else JAV_HOTWORDS
        else:
            base_prompt = GENERAL_JA_INITIAL_PROMPT if language == "ja" else DEFAULT_INITIAL_PROMPTS.get(language, "")
            effective_hotwords = hotwords

        if initial_prompt:
            effective_prompt = f"{base_prompt} {initial_prompt}".strip() if base_prompt else initial_prompt
        else:
            effective_prompt = base_prompt if base_prompt else None

        condition_on_prev = getattr(FEATURE_FLAGS, "condition_on_previous_text", False)

        try:
            transcribe_kwargs = {
                "language": language,
                "task": "transcribe",
                "word_timestamps": True,
                "condition_on_previous_text": condition_on_prev,
                "vad_filter": use_vad,
                "vad_parameters": vad_parameters if use_vad else None,
                "beam_size": 5,
                "best_of": 5,
                "temperature": [0.0, 0.2, 0.4, 0.6, 0.8],
                "repetition_penalty": 1.0,
                "no_repeat_ngram_size": 0,
                "hallucination_silence_threshold": 0.8,
                "initial_prompt": effective_prompt,
            }
            if effective_hotwords:
                transcribe_kwargs["hotwords"] = effective_hotwords

            segments_generator, info = self._model.transcribe(
                audio_data,
                **transcribe_kwargs
            )

            result_segments: list[TranscriptionSegment] = []
            chunk_duration_sec = len(audio_data) / AUDIO_CONFIG.sample_rate
            for s in segments_generator:
                if cancel_check and cancel_check():
                    logger.info("Cancelamento detectado durante 1ª passagem do chunk.")
                    break

                if progress_callback:
                    try:
                        progress_callback(min(chunk_duration_sec, float(s.end)), "transcribing")
                    except Exception:
                        pass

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
                    origin="FIRST_PASS",
                )

                # 1. Filtro imediato de Repetição Extrema (loops tipo ららら, うぅぅ, あ〜〜)
                from transcription.repetition_detector import RepetitionDetector
                is_rep, rep_reason = RepetitionDetector.is_extreme_repetition(raw_seg.final_text)
                if is_rep:
                    logger.debug(f"[ASR GUARD] Segmento repetitivo descartado: '{raw_seg.final_text}' ({rep_reason})")
                    continue

                # 2. Filtro de Microsegmentos e taxa impossível
                from transcription.microsegment_validator import MicroSegmentValidator
                is_phys_valid, phys_reason = MicroSegmentValidator.validate(raw_seg, language=language)
                if not is_phys_valid:
                    logger.debug(f"[ASR GUARD] Microsegmento/Taxa inválida descartada: '{raw_seg.final_text}' ({phys_reason})")
                    continue

                # 3. SpeechGate adaptativo: Verificar se o trecho contém fala linguística
                from transcription.speech_gate import SpeechGate, GateDecision
                local_start_idx = int(max(0.0, raw_seg.start) * AUDIO_CONFIG.sample_rate)
                local_end_idx = int(min(len(audio_data), raw_seg.end * AUDIO_CONFIG.sample_rate))
                audio_slice = audio_data[local_start_idx:local_end_idx] if local_end_idx > local_start_idx else None
                noise_floor = acoustic_profile.noise_floor_rms if acoustic_profile is not None else None

                gate_decision = SpeechGate.evaluate(raw_seg, audio_slice, noise_floor_rms=noise_floor)
                if gate_decision == GateDecision.NON_SPEECH:
                    logger.debug(f"[ASR GUARD] Vocalização não-léxica descartada pelo SpeechGate: '{raw_seg.final_text}'")
                    continue
                elif gate_decision == GateDecision.UNCERTAIN:
                    raw_seg.confidence_level = ConfidenceLevel.UNCERTAIN
                    raw_seg.is_suspicious = True
                    raw_seg.suspicion_reasons.append("Acusticamente incerto no SpeechGate")

                # 4. Análise de Confiança multi-métrica
                from transcription.confidence import ConfidenceAnalyzer
                evaluated_seg = ConfidenceAnalyzer.evaluate_segment(raw_seg, language=language)
                result_segments.append(evaluated_seg)

            if cancel_check and cancel_check():
                return result_segments

            # Filtragem de Alucinações clássicas
            from transcription.hallucination_detector import HallucinationDetector
            filtered_segments = HallucinationDetector.filter_hallucinations(result_segments, language=language)

            # 5. Retranscrição de Segunda Passagem (seletiva para trechos suspeitos)
            if FEATURE_FLAGS.use_second_pass and not (cancel_check and cancel_check()):
                if progress_callback:
                    try:
                        progress_callback(chunk_duration_sec, "retrying")
                    except Exception:
                        pass
                from transcription.retry_decoder import RetryDecoder
                filtered_segments = RetryDecoder.refine_segments(
                    engine=self,
                    audio_chunk_data=audio_data,
                    segments=filtered_segments,
                    chunk_start_sec=0.0,
                    language=language,
                    context_prompt=initial_prompt,
                    hotwords=effective_hotwords,
                )

            # 6. Passagem de Recuperação de Cobertura (Coverage Recovery Pass)
            if FEATURE_FLAGS.use_coverage_recovery and not (cancel_check and cancel_check()):
                if progress_callback:
                    try:
                        progress_callback(chunk_duration_sec, "recovering")
                    except Exception:
                        pass
                from transcription.coverage_map import SpeechCoverageMap
                from transcription.recovery import MissingSpeechRecoveryPass
                noise_floor_val = acoustic_profile.noise_floor_rms if acoustic_profile is not None else 0.002
                gaps = SpeechCoverageMap.find_uncovered_speech_gaps(
                    audio_data=audio_data,
                    segments=filtered_segments,
                    chunk_start_sec=0.0,
                    noise_floor_rms=noise_floor_val,
                )
                if gaps:
                    recovered = MissingSpeechRecoveryPass.recover_gaps(
                        engine=self,
                        audio_chunk_data=audio_data,
                        gaps=gaps,
                        chunk_start_sec=0.0,
                        language=language,
                        hotwords=effective_hotwords,
                        noise_floor_rms=noise_floor_val,
                    )
                    if recovered:
                        filtered_segments.extend(recovered)
                        filtered_segments.sort(key=lambda s: s.start)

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
