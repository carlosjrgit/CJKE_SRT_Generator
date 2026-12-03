"""
Analisador Espectral e Waveform dedicado para detecção de formantes de voz,
sussurros, ruído turbulento de respiração, zumbidos mecânicos (vibradores/motores)
e transientes de ataque articulatório na fala.
Opera 100% em NumPy vetorizado com FFT em tempo real, sem dependências externas pesadas.
"""

from dataclasses import dataclass
import logging
import numpy as np

from core.config import AUDIO_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class SpectralProfile:
    """Perfil espectral detalhado de um bloco de áudio."""
    total_energy: float = 0.0
    vocal_band_energy: float = 0.0      # Faixa 300Hz - 3400Hz (Formantes centrais da voz)
    whisper_band_energy: float = 0.0    # Faixa 1500Hz - 5000Hz (Sussurros e fricativas japonesas)
    hum_band_energy: float = 0.0        # Faixa 60Hz - 320Hz (Zumbido mecânico de vibradores/motores)
    breath_band_energy: float = 0.0     # Faixa 2500Hz - 6500Hz (Turbulência respiratória ofegante)
    vocal_ratio: float = 0.0            # Proporção de energia na faixa vocal
    whisper_ratio: float = 0.0          # Proporção de energia na faixa de sussurros
    mechanical_hum_ratio: float = 0.0   # Proporção de energia na banda de zumbido mecânico
    breath_noise_ratio: float = 0.0     # Proporção de energia na banda turbulenta de respiração
    spectral_flatness: float = 0.0      # Medida de tonalidade (baixo = harmônicos/voz, alto = ruído/respiração)
    spectral_centroid: float = 0.0      # Centro de massa espectral em Hz
    articulation_flux: float = 0.0      # Modulação espectral temporal (distingue fala articulada de zumbido/gemido constante)
    has_voice_formants: bool = False    # Presença confirmada de formantes de voz humana
    has_whisper_signature: bool = False # Presença confirmada de articulação sussurrada
    has_mechanical_hum: bool = False    # Presença dominante de zumbido mecânico estacionário (vibrador/motor)
    is_likely_breath_noise: bool = False  # Ruído turbulento de respiração sem estrutura vocal clara


class SpectralAnalyzer:
    """
    Executa Transformada Rápida de Fourier (RFFT) e análise espectral multi-banda
    para identificar voz humana, sussurros, respiração turbulenta e zumbidos mecânicos
    (vibradores, motores, ruído ambiental) mesmo em cenários de alta dinâmica ou baixo SNR.
    """

    HUM_MIN_HZ = 60.0
    HUM_MAX_HZ = 320.0
    VOCAL_MIN_HZ = 300.0
    VOCAL_MAX_HZ = 3400.0
    WHISPER_MIN_HZ = 1500.0
    WHISPER_MAX_HZ = 5000.0
    BREATH_MIN_HZ = 2500.0
    BREATH_MAX_HZ = 6500.0

    @classmethod
    def analyze_slice(
        cls,
        audio_slice: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate
    ) -> SpectralProfile:
        """
        Analisa o espectro de frequência e a modulação temporal de um segmento de áudio.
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

        # Índices das bandas acústicas
        hum_mask = (freqs >= cls.HUM_MIN_HZ) & (freqs <= cls.HUM_MAX_HZ)
        vocal_mask = (freqs >= cls.VOCAL_MIN_HZ) & (freqs <= cls.VOCAL_MAX_HZ)
        whisper_mask = (freqs >= cls.WHISPER_MIN_HZ) & (freqs <= cls.WHISPER_MAX_HZ)
        breath_mask = (freqs >= cls.BREATH_MIN_HZ) & (freqs <= cls.BREATH_MAX_HZ)

        hum_energy = float(np.sum(power_spectrum[hum_mask]))
        vocal_energy = float(np.sum(power_spectrum[vocal_mask]))
        whisper_energy = float(np.sum(power_spectrum[whisper_mask]))
        breath_energy = float(np.sum(power_spectrum[breath_mask]))

        hum_ratio = hum_energy / total_energy
        vocal_ratio = vocal_energy / total_energy
        whisper_ratio = whisper_energy / total_energy
        breath_ratio = breath_energy / total_energy

        # Centroid espectral
        sum_mag = float(np.sum(rfft_out))
        centroid = float(np.sum(freqs * rfft_out) / sum_mag) if sum_mag > 0 else 0.0

        # Medida robusta de turbulência banda-larga na faixa de respiração (2500–6500Hz):
        # Respiração ofegante espalha energia de forma difusa por grande fração dos bins da banda,
        # enquanto tons vocais/formantes concentram energia em poucos picos estreitos.
        eps = 1e-12
        geom_mean = np.exp(np.mean(np.log(power_spectrum + eps)))
        arith_mean = np.mean(power_spectrum) + eps
        flatness = float(geom_mean / arith_mean)

        breath_power_bins = power_spectrum[breath_mask]
        if len(breath_power_bins) > 0 and breath_energy > 1e-12:
            b_mean = float(np.mean(breath_power_bins))
            # Fração de bins com energia relevante (> 10% da média da banda)
            breath_spread_ratio = float(np.mean(breath_power_bins > (b_mean * 0.10)))
            active_bins = breath_power_bins[breath_power_bins > (b_mean * 0.01)]
            if len(active_bins) > 0:
                b_geom = np.exp(np.mean(np.log(active_bins + eps)))
                b_arith = np.mean(active_bins) + eps
                breath_in_band_flatness = float(b_geom / b_arith)
            else:
                breath_in_band_flatness = 0.0
        else:
            breath_spread_ratio = 0.0
            breath_in_band_flatness = 0.0

        # Modulação espectral temporal (Articulation Flux) em sub-frames de 40ms
        articulation_flux = cls._compute_articulation_flux(audio_slice, sample_rate)

        # Detecção de zumbido mecânico estacionário (vibrador/motor sem voz articulada)
        # Concentração alta em 60–320Hz, pouca energia vocal acima de 300Hz e baixa modulação temporal
        has_mechanical_hum = (
            hum_ratio >= 0.55
            and vocal_ratio < 0.28
            and articulation_flux < 0.20
            and total_energy > 1e-6
        )

        # Detecção de ruído turbulento puro de respiração (ofego/expiração pela boca):
        # Energia espalhada por larga porção dos bins em 2500–6500Hz (turbulência não-harmônica)
        # sem formantes vocais claros na faixa central (300–3400Hz).
        is_likely_breath_noise = (
            breath_ratio >= 0.45
            and breath_spread_ratio >= 0.35
            and breath_in_band_flatness >= 0.35
            and vocal_ratio < 0.30
            and total_energy > 5e-7
        )

        # Voz humana com fonação tem forte concentração em 300-3400Hz e não é zumbido puro
        has_voice = (
            not has_mechanical_hum
            and not is_likely_breath_noise
            and ((vocal_ratio >= 0.35 and total_energy > 1e-6) or (vocal_ratio >= 0.50))
        )

        # Sussurros japoneses têm energia concentrada entre 1500Hz e 5000Hz com centroid alto (> 1600Hz)
        # e não são mero ruído branco/respiração turbulenta difusa
        has_whisper = (
            not is_likely_breath_noise
            and not has_mechanical_hum
            and (whisper_ratio >= 0.30 and centroid >= 1600.0 and total_energy > 5e-7)
        )

        return SpectralProfile(
            total_energy=total_energy,
            vocal_band_energy=vocal_energy,
            whisper_band_energy=whisper_energy,
            hum_band_energy=hum_energy,
            breath_band_energy=breath_energy,
            vocal_ratio=vocal_ratio,
            whisper_ratio=whisper_ratio,
            mechanical_hum_ratio=hum_ratio,
            breath_noise_ratio=breath_ratio,
            spectral_flatness=flatness,
            spectral_centroid=centroid,
            articulation_flux=articulation_flux,
            has_voice_formants=has_voice,
            has_whisper_signature=has_whisper,
            has_mechanical_hum=has_mechanical_hum,
            is_likely_breath_noise=is_likely_breath_noise,
        )

    @staticmethod
    def _compute_articulation_flux(
        audio_slice: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        subframe_ms: int = 40,
    ) -> float:
        """
        Mede a variação espectral normalizada entre sub-frames consecutivos (0.0 a ~1.0+).
        Zumbidos contínuos de vibrador/motor ou tons constantes possuem flux muito baixo (< 0.12),
        enquanto fala articulada (ataques consonantais e sílabas) gera modulação maior.
        """
        sub_samples = max(64, int((subframe_ms / 1000.0) * sample_rate))
        n_sub = len(audio_slice) // sub_samples
        if n_sub < 3:
            return 0.0

        frames = audio_slice[: n_sub * sub_samples].reshape((n_sub, sub_samples))
        win = np.hanning(sub_samples)
        mags = np.abs(np.fft.rfft(frames * win[None, :], axis=1))

        # Normalizar cada frame pela própria norma L2 para medir mudança de timbre/articulação
        norms = np.linalg.norm(mags, axis=1, keepdims=True) + 1e-9
        norm_mags = mags / norms

        diffs = np.linalg.norm(np.diff(norm_mags, axis=0), axis=1)
        return float(np.mean(diffs))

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
        Considera presença de formantes vocais e sussurros, enquanto suprime falsos positivos
        de zumbido mecânico puro (vibrador/motor) ou respiração turbulenta pura sem voz.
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
        hanning_win = np.hanning(frame_samples)
        windowed_frames = frames * hanning_win
        rfft_all = np.abs(np.fft.rfft(windowed_frames, axis=1))
        freqs = np.fft.rfftfreq(frame_samples, d=1.0 / sample_rate)

        power_all = rfft_all ** 2
        total_p = np.sum(power_all, axis=1) + 1e-12

        hum_mask = (freqs >= cls.HUM_MIN_HZ) & (freqs <= cls.HUM_MAX_HZ)
        vocal_mask = (freqs >= cls.VOCAL_MIN_HZ) & (freqs <= cls.VOCAL_MAX_HZ)
        whisper_mask = (freqs >= cls.WHISPER_MIN_HZ) & (freqs <= cls.WHISPER_MAX_HZ)
        breath_mask = (freqs >= cls.BREATH_MIN_HZ) & (freqs <= cls.BREATH_MAX_HZ)

        hum_p = np.sum(power_all[:, hum_mask], axis=1)
        vocal_p = np.sum(power_all[:, vocal_mask], axis=1)
        whisper_p = np.sum(power_all[:, whisper_mask], axis=1)
        breath_p = np.sum(power_all[:, breath_mask], axis=1)

        hum_ratio = hum_p / total_p
        vocal_ratio = vocal_p / total_p
        whisper_ratio = whisper_p / total_p
        breath_ratio = breath_p / total_p

        # Espalhamento espectral (turbulência) dentro da banda de respiração por frame
        breath_bins_all = power_all[:, breath_mask]
        if breath_bins_all.shape[1] > 0:
            b_means = np.mean(breath_bins_all, axis=1, keepdims=True) + 1e-12
            frame_breath_spread = np.mean(breath_bins_all > (b_means * 0.10), axis=1)
        else:
            frame_breath_spread = np.zeros(num_frames, dtype=np.float32)

        # Identificar frames de zumbido mecânico puro ou respiração turbulenta pura
        is_pure_hum = (hum_ratio >= 0.62) & (vocal_ratio < 0.25)
        is_pure_breath = (breath_ratio >= 0.50) & (frame_breath_spread >= 0.35) & (vocal_ratio < 0.25)

        # Frame é ativo se:
        # 1. RMS é audível em relação ao piso (e não é zumbido/respiração pura)
        # 2. OU há concentração expressiva de formantes vocais (> 40%)
        # 3. OU há assinatura nítida de fala sussurrada (> 35% na banda de sussurros com RMS > piso * 0.6)
        base_thresh = max(0.0015, noise_floor_rms * 1.2)
        has_energy = (frame_rms >= base_thresh) & (~is_pure_hum) & (~is_pure_breath)
        has_vocal_concentrated = (vocal_ratio >= 0.40) & (frame_rms >= (noise_floor_rms * 0.8)) & (~is_pure_hum)
        has_whisper_concentrated = (
            (whisper_ratio >= 0.35)
            & (frame_rms >= (noise_floor_rms * 0.6))
            & (~is_pure_breath)
            & (~is_pure_hum)
        )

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
