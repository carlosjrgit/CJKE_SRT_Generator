"""
Segmentador Neural de Fala baseado no Silero VAD v6 (ONNX).
Recorta exclusivamente intervalos reais de fala (2s–20s) antes da transcrição ASR,
eliminando silêncios longos, reduzindo alucinações e preservando a pontuação natural.
"""

from dataclasses import dataclass
import logging
import numpy as np

from core.config import AUDIO_CONFIG

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeechWindow:
    """Intervalo de áudio contendo fala detectada pelo Silero VAD."""
    start_sample: int
    end_sample: int
    sample_rate: int = AUDIO_CONFIG.sample_rate

    @property
    def start_sec(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_sec(self) -> float:
        return self.end_sample / self.sample_rate

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.end_sample - self.start_sample) / self.sample_rate)


class SileroVADSegmenter:
    """
    Executa o modelo neural Silero VAD v6 (ONNX embutido no faster-whisper)
    para mapear turnos naturais de fala dentro de um chunk de áudio.
    """

    @classmethod
    def extract_speech_windows(
        cls,
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        threshold: float | None = None,
        neg_threshold: float | None = None,
        min_speech_duration_ms: int | None = None,
        min_silence_duration_ms: int | None = None,
        speech_pad_ms: int | None = None,
        max_speech_duration_s: float | None = None,
        merge_gap_sec: float | None = None,
        max_merged_window_sec: float | None = None,
    ) -> list[SpeechWindow]:
        """
        Detecta segmentos de fala com Silero VAD v6 e agrupa micro-rajadas muito próximas
        em janelas naturais abaixo do limite de 30s do Whisper/Kotoba.
        """
        if audio_data is None or len(audio_data) == 0:
            return []

        audio_f32 = np.asarray(audio_data, dtype=np.float32)
        total_samples = len(audio_f32)

        # Silêncio absoluto numérico dispensa rodar ONNX
        if float(np.max(np.abs(audio_f32))) < 1e-6:
            return []

        from faster_whisper.vad import get_speech_timestamps, VadOptions

        eff_threshold = threshold if threshold is not None else AUDIO_CONFIG.vad_threshold
        eff_neg = neg_threshold if neg_threshold is not None else AUDIO_CONFIG.vad_neg_threshold
        eff_min_speech = min_speech_duration_ms if min_speech_duration_ms is not None else AUDIO_CONFIG.min_speech_duration_ms
        eff_min_silence = min_silence_duration_ms if min_silence_duration_ms is not None else AUDIO_CONFIG.min_silence_duration_ms
        eff_pad = speech_pad_ms if speech_pad_ms is not None else AUDIO_CONFIG.speech_pad_ms
        eff_max_speech = max_speech_duration_s if max_speech_duration_s is not None else AUDIO_CONFIG.max_speech_duration_s
        eff_merge_gap = merge_gap_sec if merge_gap_sec is not None else AUDIO_CONFIG.merge_gap_sec
        eff_max_merged = max_merged_window_sec if max_merged_window_sec is not None else AUDIO_CONFIG.max_merged_window_sec

        vad_opts = VadOptions(
            threshold=eff_threshold,
            neg_threshold=eff_neg,
            min_speech_duration_ms=eff_min_speech,
            max_speech_duration_s=eff_max_speech,
            min_silence_duration_ms=eff_min_silence,
            speech_pad_ms=eff_pad,
        )

        raw_chunks = get_speech_timestamps(
            audio_f32,
            vad_options=vad_opts,
            sampling_rate=sample_rate,
        )

        if not raw_chunks:
            return []

        # Normalizar e agrupar rajadas adjacentes separadas por micro-pausas (< merge_gap_sec)
        # respeitando o teto de max_merged_window_sec para manter alta precisão temporal
        merged: list[SpeechWindow] = []
        max_gap_samples = int(eff_merge_gap * sample_rate)
        max_win_samples = int(eff_max_merged * sample_rate)

        for item in raw_chunks:
            st = max(0, min(total_samples, int(item["start"])))
            en = max(st, min(total_samples, int(item["end"])))
            if en <= st:
                continue

            if not merged:
                merged.append(SpeechWindow(start_sample=st, end_sample=en, sample_rate=sample_rate))
                continue

            prev = merged[-1]
            gap = st - prev.end_sample
            combined_len = en - prev.start_sample

            if gap <= max_gap_samples and combined_len <= max_win_samples:
                merged[-1] = SpeechWindow(
                    start_sample=prev.start_sample,
                    end_sample=max(prev.end_sample, en),
                    sample_rate=sample_rate,
                )
            else:
                merged.append(SpeechWindow(start_sample=st, end_sample=en, sample_rate=sample_rate))

        total_speech_sec = sum(w.duration_sec for w in merged)
        chunk_dur = total_samples / sample_rate
        logger.info(
            f"[SILERO VAD] {len(merged)} janela(s) de fala detectadas "
            f"({total_speech_sec:.1f}s / {chunk_dur:.1f}s = {(total_speech_sec / max(0.01, chunk_dur)) * 100:.1f}%)"
        )
        return merged
