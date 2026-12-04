"""
Segmentador Neural de Fala baseado no Silero VAD v6 (ONNX) — Dupla Via Anti-Deriva + Sussurros.

Melhorias v2.2:
- Reseta o estado recorrente LSTM (h, c) do Silero VAD v6 a cada 15s (overlap de 5s com max-pooling),
  eliminando a saturação/cegueira do LSTM observada em chunks longos (240s) com ruído ambiente contínuo.
- Aplica ganho RMS local limitado (máx. +10 dB, piso -50 dB) APENAS sobre a cópia entregue ao VAD
  para detectar diálogos cochichados/sussurrados (-30 dB a -42 dB), preservando o áudio cru intocado
  para o Kotoba-Whisper / Whisper.
- Mantém janelas de fala curtas (teto 12s / agrupamento 11s) para evitar truncamento e perda de
  alinhamento temporal em modelos destilados (Kotoba-Whisper v2.0).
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
    com proteção anti-deriva LSTM e realce limitado exclusivo para detecção de sussurros.
    """

    @staticmethod
    def _apply_bounded_vad_gain(
        audio_slice: np.ndarray,
        target_db: float = AUDIO_CONFIG.vad_whisper_boost_target_db,
        max_gain_db: float = AUDIO_CONFIG.vad_whisper_boost_max_db,
        floor_db: float = AUDIO_CONFIG.vad_whisper_boost_floor_db,
    ) -> np.ndarray:
        """
        Aplica ganho RMS suave e limitado APENAS na cópia de detecção do VAD para recuperar
        cochichos/sussurros (-42 dB a -26 dB) sem amplificar silêncio morto (< floor_db)
        nem saturar picos (soft peak limit em 0.92). Nunca altera o áudio original do ASR.
        """
        if audio_slice is None or len(audio_slice) == 0 or max_gain_db <= 0.0:
            return audio_slice

        rms = float(np.sqrt(np.mean(audio_slice * audio_slice) + 1e-12))
        rms_db = 20.0 * np.log10(rms)
        if rms_db < floor_db or rms_db >= target_db:
            return audio_slice

        gain_db = min(float(max_gain_db), float(target_db) - rms_db)
        gain_lin = float(10.0 ** (gain_db / 20.0))
        boosted = audio_slice * gain_lin

        peak = float(np.max(np.abs(boosted)))
        if peak > 0.92:
            boosted = boosted * (0.92 / peak)

        return boosted.astype(np.float32, copy=False)

    @classmethod
    def _compute_drift_free_speech_probs(
        cls,
        audio_f32: np.ndarray,
        sample_rate: int,
        sub_window_sec: float,
        overlap_sec: float,
        apply_whisper_boost: bool = True,
    ) -> np.ndarray:
        """
        Calcula probabilidades frame-a-frame (512 amostras = 32 ms a 16 kHz) resetando
        o LSTM do Silero VAD v6 a cada `sub_window_sec` com `overlap_sec` de sobreposição
        e combinação por máximo (max-pooling), impedindo deriva/saturação em cenas longas.
        """
        from faster_whisper.vad import get_vad_model

        num_samples = 512
        total_samples = len(audio_f32)
        n_frames = (total_samples + num_samples - 1) // num_samples
        probs = np.zeros(n_frames, dtype=np.float32)

        vad_model = get_vad_model()
        sub_frames = max(10, int(round(sub_window_sec * sample_rate / num_samples)))
        ov_frames = max(0, min(sub_frames - 1, int(round(overlap_sec * sample_rate / num_samples))))
        step_frames = max(1, sub_frames - ov_frames)

        for f0 in range(0, n_frames, step_frames):
            f1 = min(n_frames, f0 + sub_frames)
            s0 = f0 * num_samples
            s1 = min(total_samples, f1 * num_samples)
            sl = audio_f32[s0:s1]

            if apply_whisper_boost:
                sl = cls._apply_bounded_vad_gain(sl)

            rem = len(sl) % num_samples
            if rem:
                sl_in = np.pad(sl, (0, num_samples - rem)).astype(np.float32, copy=False)
            else:
                # Cópia gravável exigida pelo SileroVADModel do faster-whisper
                sl_in = np.array(sl, dtype=np.float32, copy=True)

            sub_p = vad_model(sl_in, num_samples=num_samples).reshape(-1)
            count = min(f1 - f0, len(sub_p))
            if count > 0:
                probs[f0 : f0 + count] = np.maximum(probs[f0 : f0 + count], sub_p[:count])

            if f1 >= n_frames:
                break

        return probs

    @staticmethod
    def _probs_to_speech_chunks(
        probs: np.ndarray,
        total_samples: int,
        sample_rate: int,
        threshold: float,
        neg_threshold: float,
        min_speech_duration_ms: int,
        min_silence_duration_ms: int,
        speech_pad_ms: int,
        max_speech_duration_s: float,
    ) -> list[dict[str, int]]:
        """Converte a curva de probabilidade VAD em intervalos com histerese, padding e teto de duração."""
        num_samples = 512
        min_speech_samples = sample_rate * min_speech_duration_ms / 1000.0
        speech_pad_samples = int(sample_rate * speech_pad_ms / 1000.0)
        max_speech_samples = max(
            min_speech_samples,
            sample_rate * max_speech_duration_s - num_samples - 2 * speech_pad_samples,
        )
        min_silence_samples = sample_rate * min_silence_duration_ms / 1000.0
        min_silence_samples_at_max_speech = sample_rate * 98 / 1000.0

        triggered = False
        speeches: list[dict[str, int]] = []
        current_speech: dict[str, int] = {}
        temp_end = 0
        prev_end = 0
        next_start = 0

        for i, speech_prob in enumerate(probs):
            pos = num_samples * i
            if (speech_prob >= threshold) and temp_end:
                temp_end = 0
                if next_start < prev_end:
                    next_start = pos

            if (speech_prob >= threshold) and not triggered:
                triggered = True
                current_speech["start"] = pos
                continue

            if triggered and (pos - current_speech["start"]) > max_speech_samples:
                if prev_end:
                    current_speech["end"] = prev_end
                    speeches.append(current_speech)
                    current_speech = {}
                    if next_start < prev_end:
                        triggered = False
                    else:
                        current_speech["start"] = next_start
                    prev_end = next_start = temp_end = 0
                else:
                    current_speech["end"] = pos
                    speeches.append(current_speech)
                    current_speech = {}
                    prev_end = next_start = temp_end = 0
                    triggered = False
                    continue

            if (speech_prob < neg_threshold) and triggered:
                if not temp_end:
                    temp_end = pos
                if (pos - temp_end) > min_silence_samples_at_max_speech:
                    prev_end = temp_end
                if (pos - temp_end) < min_silence_samples:
                    continue
                else:
                    current_speech["end"] = temp_end
                    if (current_speech["end"] - current_speech["start"]) > min_speech_samples:
                        speeches.append(current_speech)
                    current_speech = {}
                    prev_end = next_start = temp_end = 0
                    triggered = False
                    continue

        if current_speech and (total_samples - current_speech["start"]) > min_speech_samples:
            current_speech["end"] = total_samples
            speeches.append(current_speech)

        # Aplicar padding suave sem gerar sobreposição entre janelas adjacentes
        for i, speech in enumerate(speeches):
            if i == 0:
                speech["start"] = max(0, speech["start"] - speech_pad_samples)
            if i != len(speeches) - 1:
                silence_dur = speeches[i + 1]["start"] - speech["end"]
                if silence_dur < 2 * speech_pad_samples:
                    half = max(0, silence_dur // 2)
                    speech["end"] += half
                    speeches[i + 1]["start"] = max(0, speeches[i + 1]["start"] - half)
                else:
                    speech["end"] = min(total_samples, speech["end"] + speech_pad_samples)
                    speeches[i + 1]["start"] = max(0, speeches[i + 1]["start"] - speech_pad_samples)
            else:
                speech["end"] = min(total_samples, speech["end"] + speech_pad_samples)

        return speeches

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
        lstm_reset_sec: float | None = None,
        lstm_overlap_sec: float | None = None,
        apply_whisper_boost: bool = True,
    ) -> list[SpeechWindow]:
        """
        Detecta segmentos de fala com Silero VAD v6 (anti-deriva LSTM + realce de sussurros)
        e agrupa micro-rajadas próximas em janelas naturais otimizadas para Kotoba/Whisper.
        """
        if audio_data is None or len(audio_data) == 0:
            return []

        audio_f32 = np.asarray(audio_data, dtype=np.float32)
        total_samples = len(audio_f32)

        # Silêncio absoluto numérico dispensa rodar ONNX
        if float(np.max(np.abs(audio_f32))) < 1e-6:
            return []

        eff_threshold = threshold if threshold is not None else AUDIO_CONFIG.vad_threshold
        eff_neg = neg_threshold if neg_threshold is not None else AUDIO_CONFIG.vad_neg_threshold
        eff_min_speech = min_speech_duration_ms if min_speech_duration_ms is not None else AUDIO_CONFIG.min_speech_duration_ms
        eff_min_silence = min_silence_duration_ms if min_silence_duration_ms is not None else AUDIO_CONFIG.min_silence_duration_ms
        eff_pad = speech_pad_ms if speech_pad_ms is not None else AUDIO_CONFIG.speech_pad_ms
        eff_max_speech = max_speech_duration_s if max_speech_duration_s is not None else AUDIO_CONFIG.max_speech_duration_s
        eff_merge_gap = merge_gap_sec if merge_gap_sec is not None else AUDIO_CONFIG.merge_gap_sec
        eff_max_merged = max_merged_window_sec if max_merged_window_sec is not None else AUDIO_CONFIG.max_merged_window_sec
        eff_reset_sec = lstm_reset_sec if lstm_reset_sec is not None else AUDIO_CONFIG.vad_lstm_reset_sec
        eff_overlap_sec = lstm_overlap_sec if lstm_overlap_sec is not None else AUDIO_CONFIG.vad_lstm_overlap_sec

        if sample_rate == 16000 and eff_reset_sec > 0:
            probs = cls._compute_drift_free_speech_probs(
                audio_f32=audio_f32,
                sample_rate=sample_rate,
                sub_window_sec=eff_reset_sec,
                overlap_sec=eff_overlap_sec,
                apply_whisper_boost=apply_whisper_boost,
            )
            raw_chunks = cls._probs_to_speech_chunks(
                probs=probs,
                total_samples=total_samples,
                sample_rate=sample_rate,
                threshold=eff_threshold,
                neg_threshold=eff_neg,
                min_speech_duration_ms=eff_min_speech,
                min_silence_duration_ms=eff_min_silence,
                speech_pad_ms=eff_pad,
                max_speech_duration_s=eff_max_speech,
            )
        else:
            from faster_whisper.vad import get_speech_timestamps, VadOptions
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
