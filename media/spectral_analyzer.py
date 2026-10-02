"""
Analisador Espectral e Waveform dedicado para detecção de formantes de voz,
sussurros e transientes de ataque na fala.
Opera 100% em NumPy vetorizado com FFT em tempo real, sem dependências externas pesadas.
"""

from dataclasses import dataclass
from typing import Sequence
import logging
import numpy as np

from core.config import AUDIO_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class SpectralProfile:
    """Perfil espectral de um bloco de áudio."""
    total_energy: float = 0.0
    vocal_band_energy: float = 0.0      # Faixa 300Hz - 3400Hz (Formantes centrais da voz)
    whisper_band_energy: float = 0.0    # Faixa 1500Hz - 5000Hz (Sussurros e fricativas japonesas)
    vocal_ratio: float = 0.0            # Proporção de energia na faixa vocal
    whisper_ratio: float = 0.0          # Proporção de energia na faixa de sussurros
    spectral_flatness: float = 0.0      # Medida de tonalidade (baixo = harmônicos/voz, alto = ruído branco)
    spectral_centroid: float = 0.0      # Centro de massa espectral em Hz
    has_voice_formants: bool = False    # Presença confirmada de formantes de voz humana
    has_whisper_signature: bool = False # Presença confirmada de articulação sussurrada


class SpectralAnalyzer:
    """
    Executa Transformada Rápida de Fourier (RFFT) e análise espectral
    para identificar voz humana e sussurros mesmo quando o volume RMS é muito baixo
    ou encoberto por trilha sonora de fundo.
    """

    VOCAL_MIN_HZ = 300.0
    VOCAL_MAX_HZ = 3400.0
    WHISPER_MIN_HZ = 1500.0
    WHISPER_MAX_HZ = 5000.0

    @classmethod
    def analyze_slice(
        cls,
        audio_slice: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate
    ) -> SpectralProfile:
        """
        Analisa o espectro de frequência de um segmento de áudio.
        """
        if audio_slice is None or len(audio_slice) < 64:
            return SpectralProfile()

        # Janela de Hanning para suavizar bordas
        n_samples = len(audio_slice)
        window = np.hanning(n_samples)
        windowed = audio_slice * window

        # Magnitude do espectro RFFT
        rfft_out = np.abs(np.fft.rfft(windowed))
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)

        # Potência espectral
        power_spectrum = rfft_out ** 2
        total_energy = float(np.sum(power_spectrum))
        if total_energy <= 1e-12:
            return SpectralProfile()

        # Índices das bandas
        vocal_mask = (freqs >= cls.VOCAL_MIN_HZ) & (freqs <= cls.VOCAL_MAX_HZ)
        whisper_mask = (freqs >= cls.WHISPER_MIN_HZ) & (freqs <= cls.WHISPER_MAX_HZ)

        vocal_energy = float(np.sum(power_spectrum[vocal_mask]))
        whisper_energy = float(np.sum(power_spectrum[whisper_mask]))

        vocal_ratio = vocal_energy / total_energy
        whisper_ratio = whisper_energy / total_energy

        # Centroid espectral
        centroid = float(np.sum(freqs * rfft_out) / np.sum(rfft_out)) if np.sum(rfft_out) > 0 else 0.0

        # Spectral Flatness (Média geométrica / Média aritmética da potência)
        # Evitar log(0) adicionando pequeno epsilon
        eps = 1e-12
        geom_mean = np.exp(np.mean(np.log(power_spectrum + eps)))
        arith_mean = np.mean(power_spectrum) + eps
        flatness = float(geom_mean / arith_mean)

        # Regras de detecção:
        # Voz humana com fonação tem forte concentração em 300-3400Hz e não é perfeitamente plana
        has_voice = (vocal_ratio >= 0.35 and total_energy > 1e-6) or (vocal_ratio >= 0.50)

        # Sussurros japoneses têm energia concentrada entre 1500Hz e 5000Hz com centroid mais alto (> 1800Hz)
        has_whisper = (whisper_ratio >= 0.30 and centroid >= 1600.0 and total_energy > 5e-7)

        return SpectralProfile(
            total_energy=total_energy,
            vocal_band_energy=vocal_energy,
            whisper_band_energy=whisper_energy,
            vocal_ratio=vocal_ratio,
            whisper_ratio=whisper_ratio,
            spectral_flatness=flatness,
            spectral_centroid=centroid,
            has_voice_formants=has_voice,
            has_whisper_signature=has_whisper,
        )

    @classmethod
    def compute_spectral_activity_mask(
        cls,
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        frame_ms: int = 100,
        noise_floor_rms: float = 0.002,
    ) -> np.ndarray:
        """
        Gera uma máscara booleana por frame indicando se há atividade vocal/espectral relevante.
        Diferente do RMS simples, considera a presença de formantes vocais e sussurros.
        """
        if len(audio_data) == 0:
            return np.empty(0, dtype=bool)

        frame_samples = max(1, int((frame_ms / 1000.0) * sample_rate))
        num_frames = len(audio_data) // frame_samples
        if num_frames == 0:
            return np.empty(0, dtype=bool)

        truncated = audio_data[: num_frames * frame_samples]
        frames = truncated.reshape((num_frames, frame_samples))
        
        # Calcular RMS básico de cada frame
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))

        # FFT por frame vetorizada
        # Janela de Hanning aplicada a todos os frames
        hanning_win = np.hanning(frame_samples)
        windowed_frames = frames * hanning_win
        rfft_all = np.abs(np.fft.rfft(windowed_frames, axis=1))
        freqs = np.fft.rfftfreq(frame_samples, d=1.0 / sample_rate)

        power_all = rfft_all ** 2
        total_p = np.sum(power_all, axis=1) + 1e-12

        vocal_mask = (freqs >= cls.VOCAL_MIN_HZ) & (freqs <= cls.VOCAL_MAX_HZ)
        whisper_mask = (freqs >= cls.WHISPER_MIN_HZ) & (freqs <= cls.WHISPER_MAX_HZ)

        vocal_p = np.sum(power_all[:, vocal_mask], axis=1)
        whisper_p = np.sum(power_all[:, whisper_mask], axis=1)

        vocal_ratio = vocal_p / total_p
        whisper_ratio = whisper_p / total_p

        # Frame é ativo se:
        # 1. RMS é audível em relação ao piso
        # 2. OU há concentração expressiva de formantes vocais (> 40%)
        # 3. OU há assinatura nítida de fala sussurrada (> 35% na banda de sussurros com RMS > piso * 0.7)
        base_thresh = max(0.0015, noise_floor_rms * 1.2)
        has_energy = frame_rms >= base_thresh
        has_vocal_concentrated = (vocal_ratio >= 0.40) & (frame_rms >= (noise_floor_rms * 0.8))
        has_whisper_concentrated = (whisper_ratio >= 0.35) & (frame_rms >= (noise_floor_rms * 0.6))

        activity_mask = has_energy | has_vocal_concentrated | has_whisper_concentrated
        return activity_mask

    @classmethod
    def detect_transient_onsets(
        cls,
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        hop_ms: int = 20,
        flux_threshold: float = 1.8,
    ) -> list[float]:
        """
        Calcula o Spectral Flux (derivada espectral) para identificar o início exato
        de consoantes de ataque (transientes de fala). Retorna lista de segundos.
        """
        if len(audio_data) < sample_rate * 0.1:
            return []

        frame_samples = int(0.04 * sample_rate)  # 40ms frame
        hop_samples = int((hop_ms / 1000.0) * sample_rate)

        num_frames = (len(audio_data) - frame_samples) // hop_samples
        if num_frames < 2:
            return []

        # Extrair espectros para cada salto
        spectra = []
        win = np.hanning(frame_samples)
        for i in range(num_frames):
            idx = i * hop_samples
            frame = audio_data[idx: idx + frame_samples] * win
            spec = np.abs(np.fft.rfft(frame))
            spectra.append(spec)

        spectra_mat = np.array(spectra)  # (num_frames, bins)

        # Spectral Flux: soma das diferenças positivas consecutivas
        diff = np.diff(spectra_mat, axis=0)
        pos_diff = np.maximum(0.0, diff)
        flux = np.sum(pos_diff, axis=1)

        mean_flux = np.mean(flux) if len(flux) > 0 else 1.0
        thresh = mean_flux * flux_threshold

        onsets = []
        for i, val in enumerate(flux):
            if val > thresh:
                time_sec = (i * hop_samples) / sample_rate
                # Evitar duplicatas em menos de 80ms
                if not onsets or (time_sec - onsets[-1]) > 0.08:
                    onsets.append(time_sec)

        return onsets
