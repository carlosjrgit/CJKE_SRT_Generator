"""
Analisador acústico adaptativo para estimativa de perfil de áudio, noise floor,
dynamic range e calibração dinâmica de limiares de VAD e SpeechGate.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import logging
import numpy as np

from core.config import AUDIO_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class AcousticProfile:
    """Perfil acústico global ou local de um arquivo de áudio."""
    global_rms: float = 0.02
    noise_floor_rms: float = 0.002
    peak_rms: float = 0.10
    p95_rms: float = 0.12
    dynamic_range_db: float = 30.0
    estimated_snr_db: float = 20.0
    is_low_volume: bool = False
    is_high_noise: bool = False
    is_wide_dynamic_range: bool = False  # Característico de cenas JAV (sussurros <-> gritos)
    has_persistent_hum: bool = False     # Zumbido mecânico/motor estacionário detectado
    suggested_vad_threshold: float = 0.40
    suggested_speech_pad_ms: int = 400

    def to_dict(self) -> dict:
        return {
            "global_rms": self.global_rms,
            "noise_floor_rms": self.noise_floor_rms,
            "peak_rms": self.peak_rms,
            "p95_rms": self.p95_rms,
            "dynamic_range_db": self.dynamic_range_db,
            "estimated_snr_db": self.estimated_snr_db,
            "is_low_volume": self.is_low_volume,
            "is_high_noise": self.is_high_noise,
            "is_wide_dynamic_range": self.is_wide_dynamic_range,
            "has_persistent_hum": self.has_persistent_hum,
            "suggested_vad_threshold": self.suggested_vad_threshold,
            "suggested_speech_pad_ms": self.suggested_speech_pad_ms,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AcousticProfile":
        return cls(
            global_rms=float(data.get("global_rms", 0.02)),
            noise_floor_rms=float(data.get("noise_floor_rms", 0.002)),
            peak_rms=float(data.get("peak_rms", 0.10)),
            p95_rms=float(data.get("p95_rms", 0.12)),
            dynamic_range_db=float(data.get("dynamic_range_db", 30.0)),
            estimated_snr_db=float(data.get("estimated_snr_db", 20.0)),
            is_low_volume=bool(data.get("is_low_volume", False)),
            is_high_noise=bool(data.get("is_high_noise", False)),
            is_wide_dynamic_range=bool(data.get("is_wide_dynamic_range", False)),
            has_persistent_hum=bool(data.get("has_persistent_hum", False)),
            suggested_vad_threshold=float(data.get("suggested_vad_threshold", 0.40)),
            suggested_speech_pad_ms=int(data.get("suggested_speech_pad_ms", 400)),
        )


class AcousticProfileAnalyzer:
    """
    Analisa características acústicas através de streaming ou amostragem leve
    sem carregar o vídeo inteiro na memória RAM.
    """

    @staticmethod
    def analyze_audio_array(
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        window_ms: int = 100
    ) -> AcousticProfile:
        """
        Analisa um bloco de áudio float32 e calcula métricas estatísticas robustas.
        """
        if len(audio_data) == 0:
            return AcousticProfile()

        window_samples = max(1, int((window_ms / 1000.0) * sample_rate))
        num_windows = len(audio_data) // window_samples

        if num_windows < 2:
            rms = float(np.sqrt(np.mean(audio_data**2)))
            return AcousticProfile(
                global_rms=rms,
                noise_floor_rms=max(0.0005, rms * 0.3),
                peak_rms=max(rms, 0.01),
                suggested_vad_threshold=0.40
            )

        # Truncar para número exato de janelas e calcular RMS por janela
        truncated = audio_data[: num_windows * window_samples]
        reshaped = truncated.reshape((num_windows, window_samples))
        window_energies = np.sqrt(np.mean(reshaped**2, axis=1))

        # Percentis estatísticos
        p10 = float(np.percentile(window_energies, 10))  # Noise floor
        p50 = float(np.percentile(window_energies, 50))  # Mediana
        p90 = float(np.percentile(window_energies, 90))  # Picos de fala
        p95 = float(np.percentile(window_energies, 95))  # Picos intensos (gritos/exclamações)
        global_rms = float(np.sqrt(np.mean(audio_data**2)))

        noise_floor = max(0.0001, p10)
        peak_rms = max(noise_floor * 1.5, p90)
        p95_rms = max(peak_rms, p95)

        # Dynamic range e SNR estimado em dB
        if noise_floor > 0 and peak_rms > noise_floor:
            dyn_range_db = float(20.0 * np.log10(peak_rms / noise_floor))
        else:
            dyn_range_db = 10.0

        p95_to_p50_db = float(20.0 * np.log10(max(p95_rms, 1e-6) / max(p50, 1e-6)))
        estimated_snr_db = float(20.0 * np.log10(max(p50, noise_floor) / noise_floor))

        is_low_vol = global_rms < 0.015 or p50 < 0.008
        is_high_noise = (noise_floor / max(0.0001, p50)) > 0.45 or dyn_range_db < 15.0
        is_wide_dynamic_range = dyn_range_db >= 26.0 or p95_to_p50_db >= 12.0

        # Detectar presença de zumbido mecânico persistente (ex: vibrador, motor de carro/trem)
        from media.spectral_analyzer import SpectralAnalyzer
        spec_global = SpectralAnalyzer.analyze_slice(audio_data[: min(len(audio_data), sample_rate * 6)], sample_rate)
        has_persistent_hum = spec_global.has_mechanical_hum or (spec_global.mechanical_hum_ratio >= 0.48)

        # VAD Adaptativo:
        # Se o áudio for muito baixo, ruidoso ou com ampla faixa dinâmica (sussurros <-> gritos),
        # usar limiar mais suave e padding ampliado para não cortar murmúrios ou finais de frase.
        if is_low_vol and is_high_noise:
            vad_thresh = 0.28
            speech_pad = 500
        elif is_low_vol or is_wide_dynamic_range:
            vad_thresh = 0.30
            speech_pad = 480
        elif is_high_noise or has_persistent_hum:
            vad_thresh = 0.36
            speech_pad = 450
        else:
            vad_thresh = 0.44
            speech_pad = 380

        vad_thresh = max(0.25, min(0.55, vad_thresh))

        logger.debug(
            f"[ACOUSTIC PROFILE] RMS: {global_rms:.4f}, Floor (p10): {noise_floor:.5f}, "
            f"Peak (p90/p95): {peak_rms:.4f}/{p95_rms:.4f}, DynRange: {dyn_range_db:.1f}dB, "
            f"SNR: {estimated_snr_db:.1f}dB, WideDyn: {is_wide_dynamic_range}, Hum: {has_persistent_hum}, "
            f"VAD Thresh: {vad_thresh:.2f}"
        )

        return AcousticProfile(
            global_rms=global_rms,
            noise_floor_rms=noise_floor,
            peak_rms=peak_rms,
            p95_rms=p95_rms,
            dynamic_range_db=dyn_range_db,
            estimated_snr_db=estimated_snr_db,
            is_low_volume=is_low_vol,
            is_high_noise=is_high_noise,
            is_wide_dynamic_range=is_wide_dynamic_range,
            has_persistent_hum=has_persistent_hum,
            suggested_vad_threshold=vad_thresh,
            suggested_speech_pad_ms=speech_pad,
        )

    @classmethod
    def analyze_file_sampled(
        cls,
        video_path: str | Path,
        total_duration_sec: float,
        audio_track_index: int = 0,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        num_samples: int = 6,
        sample_duration_sec: float = 4.0,
    ) -> AcousticProfile:
        """
        Mede o perfil global amostrando pequenos trechos distribuídos ao longo do arquivo
        sem gerar arquivos intermediários gigantes nem decodificar todo o vídeo de uma vez.
        """
        from media.audio_extractor import AudioExtractor

        if total_duration_sec <= 0:
            return AcousticProfile()

        # Se o vídeo for menor que 30s, extrair o trecho inteiro
        if total_duration_sec <= 30.0:
            audio = AudioExtractor.extract_chunk_to_numpy(
                video_path, 0.0, total_duration_sec, audio_track_index, sample_rate
            )
            return cls.analyze_audio_array(audio, sample_rate)

        # Distribuir pontos de amostragem
        step = (total_duration_sec - sample_duration_sec) / max(1, num_samples)
        sample_arrays: list[np.ndarray] = []

        for i in range(num_samples):
            st = i * step
            et = min(total_duration_sec, st + sample_duration_sec)
            try:
                chunk = AudioExtractor.extract_chunk_to_numpy(
                    video_path, st, et, audio_track_index, sample_rate
                )
                if len(chunk) > 0:
                    sample_arrays.append(chunk)
            except Exception as e:
                logger.warning(f"Falha ao amostrar trecho acústico {st:.1f}s-{et:.1f}s: {e}")

        if not sample_arrays:
            return AcousticProfile()

        combined_sample = np.concatenate(sample_arrays)
        return cls.analyze_audio_array(combined_sample, sample_rate)
