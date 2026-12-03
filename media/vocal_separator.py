"""
Módulo de Separação Vocal por IA, Supressão de Zumbido Mecânico e Pré-Realce Acústico.
Suporta integração modular com Demucs (Meta AI) para extração de stems vocais,
atenuação adaptativa de zumbidos estacionários (vibradores/motores),
soft limiter dinâmico (protege sussurros contra picos de gritos) e realce espectral em NumPy.
"""

from pathlib import Path
import logging
import shutil
import numpy as np

from core.config import AUDIO_CONFIG, FEATURE_FLAGS

logger = logging.getLogger(__name__)


class VocalSeparator:
    """
    Gerencia a limpeza acústica e remoção de trilha sonora / zumbidos mecânicos para
    alimentar o Whisper com vozes mais inteligíveis em toda a faixa dinâmica (sussurros a gritos).
    """

    @staticmethod
    def is_demucs_available() -> bool:
        """Verifica se o pacote Python ou CLI do Demucs está instalado no sistema."""
        try:
            import demucs
            return True
        except ImportError:
            pass

        return shutil.which("demucs") is not None

    @classmethod
    def process_audio_chunk(
        cls,
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        use_ai_separation: bool | None = None,
    ) -> np.ndarray:
        """
        Processa o áudio aplicando:
        1. Separação vocal por IA (Demucs) se habilitada/disponível;
        2. Atenuação adaptativa de zumbido mecânico estacionário (vibradores/motores) se habilitada;
        3. Realce espectral passa-faixa + soft limiter dinâmico para preservar sussurros e evitar clipping.
        """
        if len(audio_data) == 0:
            return audio_data

        processed = audio_data.astype(np.float32, copy=False)
        should_separate = use_ai_separation if use_ai_separation is not None else FEATURE_FLAGS.use_vocal_separation

        if should_separate and cls.is_demucs_available():
            try:
                logger.info("[VOCAL SEPARATOR] Aplicando separação vocal via Demucs na GPU/CPU...")
                processed = cls._separate_with_demucs(processed, sample_rate)
            except Exception as e:
                logger.warning(f"[VOCAL SEPARATOR] Demucs falhou, usando realce espectral nativo: {e}")

        # Atenuação conservadora de zumbido estacionário estreito (vibradores/motores/AC)
        if (
            getattr(FEATURE_FLAGS, "use_mechanical_hum_suppression", False)
            and len(processed) >= int(0.5 * sample_rate)
        ):
            processed = cls.suppress_stationary_hum(processed, sample_rate=sample_rate)

        # Realce espectral passa-faixa com ênfase de formantes + fricativas/sussurros e soft limiter
        if FEATURE_FLAGS.use_vocal_enhancer:
            processed = cls.apply_vocal_bandpass_filter(processed, sample_rate=sample_rate)

        return processed

    @staticmethod
    def apply_soft_limiter(
        audio_data: np.ndarray,
        threshold: float = 0.85,
        ceiling: float = 0.98,
    ) -> np.ndarray:
        """
        Limitador dinâmico soft-knee (tanh) que comprime suavemente apenas picos abruptos
        (gritos/exclamações), impedindo que um pico isolado em um chunk de 4 minutos
        reduza o ganho global e apague sussurros em outros trechos do mesmo chunk.
        """
        if len(audio_data) == 0:
            return audio_data

        audio = audio_data.astype(np.float32, copy=True)
        abs_audio = np.abs(audio)
        over_mask = abs_audio > threshold

        if np.any(over_mask):
            headroom = max(1e-4, ceiling - threshold)
            excess = (abs_audio[over_mask] - threshold) / headroom
            compressed = threshold + headroom * np.tanh(excess)
            audio[over_mask] = np.sign(audio[over_mask]) * compressed

        return np.clip(audio, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def suppress_stationary_hum(
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        frame_size: int = 1024,
        hum_min_hz: float = 60.0,
        hum_max_hz: float = 650.0,
        attenuation_floor: float = 0.30,
    ) -> np.ndarray:
        """
        Atenua de forma conservadora zumbidos mecânicos estacionários de banda estreita
        (ex: vibradores elétricos, motores de carro/trem, zumbido de rede) usando STFT
        com janela Hanning e sobreposição de 50% (COLA).
        Preserva vozes humanas sobrepostas atuando apenas em bins estacionários de pico estreito.
        """
        n_samples = len(audio_data)
        if n_samples < frame_size * 4:
            return audio_data

        hop = frame_size // 2
        n_frames = 1 + (n_samples - frame_size) // hop
        if n_frames < 6:
            return audio_data

        window = np.hanning(frame_size).astype(np.float32)
        freqs = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)
        hum_band_idx = np.where((freqs >= hum_min_hz) & (freqs <= hum_max_hz))[0]
        if len(hum_band_idx) < 5:
            return audio_data

        # Extrair matriz de frames com stride vetorizado
        frame_starts = np.arange(n_frames) * hop
        indices = frame_starts[:, None] + np.arange(frame_size)[None, :]
        frames = audio_data[indices] * window[None, :]

        stft = np.fft.rfft(frames, axis=1)
        mag = np.abs(stft)

        # Estatísticas temporais por bin: zumbido estacionário mantém energia elevada mesmo no p15
        p15_mag = np.percentile(mag, 15, axis=0)
        p85_mag = np.percentile(mag, 85, axis=0) + 1e-8
        stationarity = p15_mag / p85_mag  # Alto (> 0.45) = sinal persistente constante

        # Comparar cada bin na banda de zumbido com a mediana local de seus vizinhos espectrais
        hum_p15 = p15_mag[hum_band_idx]
        median_band = float(np.median(hum_p15)) + 1e-8
        prominence = hum_p15 / median_band

        # Identificar bins com pico estreito proeminente E estacionário no tempo
        stationary_hum_mask = (prominence > 2.4) & (stationarity[hum_band_idx] > 0.42)
        if not np.any(stationary_hum_mask):
            return audio_data

        target_bins = hum_band_idx[stationary_hum_mask]
        logger.debug(
            f"[VOCAL SEPARATOR] {len(target_bins)} bin(s) de zumbido mecânico estacionário detectados "
            f"({freqs[target_bins[0]]:.0f}–{freqs[target_bins[-1]]:.0f} Hz). Aplicando atenuação suave."
        )

        # Subtração espectral suave (Wiener-like) apenas nos bins identificados
        gain_matrix = np.ones_like(mag, dtype=np.float32)
        for b in target_bins:
            noise_est = p15_mag[b]
            bin_mag = mag[:, b] + 1e-8
            # Quanto mais próximo do piso estacionário, mais atenua; se voz forte sobrepor, preserva
            g = np.clip(1.0 - (0.80 * noise_est / bin_mag), attenuation_floor, 1.0)
            gain_matrix[:, b] = g

        cleaned_stft = stft * gain_matrix
        cleaned_frames = np.fft.irfft(cleaned_stft, n=frame_size, axis=1).astype(np.float32)

        # Reconstrução Overlap-Add (OLA) com normalização da soma de janelas
        output = np.zeros(n_samples, dtype=np.float32)
        win_norm = np.zeros(n_samples, dtype=np.float32)
        win_sq = window ** 2

        for i in range(n_frames):
            st = i * hop
            en = st + frame_size
            output[st:en] += cleaned_frames[i] * window
            win_norm[st:en] += win_sq

        valid = win_norm > 1e-6
        output[valid] /= win_norm[valid]
        # Preservar eventual cauda residual menor que hop
        tail_start = (n_frames - 1) * hop + frame_size
        if tail_start < n_samples:
            output[tail_start:] = audio_data[tail_start:]

        return output

    @staticmethod
    def apply_vocal_bandpass_filter(
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        low_cut: float = 105.0,
        high_cut: float = 6800.0,
        boost_vocal_band: bool = True,
    ) -> np.ndarray:
        """
        Filtro espectral via RFFT em NumPy que atenua subgraves de música/motores (< 105Hz)
        e chiados de alta frequência (> 6800Hz), aplicando ganho na faixa de formantes vocais
        (300Hz–3400Hz) e ênfase adicional de inteligibilidade/fricativas (2000Hz–4800Hz) para
        sussurros femininos e consoantes abafadas, finalizado com soft limiter dinâmico.
        """
        if len(audio_data) < 128:
            return audio_data

        n_samples = len(audio_data)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        spec = np.fft.rfft(audio_data)

        # Máscara de corte suave nas extremidades (atenuação de graves/rumble e chiados extremos)
        gain_curve = np.ones_like(freqs, dtype=np.float32)

        # Atenuação suave abaixo de low_cut (preserva registro grave masculino acima de ~105Hz)
        low_mask = freqs < low_cut
        gain_curve[low_mask] = np.clip(freqs[low_mask] / max(1.0, low_cut), 0.05, 1.0)

        # Atenuação suave acima de high_cut (remove chiado de fita / ruído de alta frequência)
        high_mask = freqs > high_cut
        gain_curve[high_mask] = np.clip(1.0 - ((freqs[high_mask] - high_cut) / 1800.0), 0.05, 1.0)

        # Realce balanceado de formantes vocais + banda de sussurros/consoantes
        if boost_vocal_band:
            is_jav = getattr(FEATURE_FLAGS, "is_jav_profile", False)
            vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
            gain_curve[vocal_mask] *= 1.28 if is_jav else 1.35

            if is_jav:
                # Ênfase suave em 2000–4800 Hz melhora clareza de sussurros e consoantes soprosas
                clarity_mask = (freqs >= 2000.0) & (freqs <= 4800.0)
                gain_curve[clarity_mask] *= 1.15

        filtered_spec = spec * gain_curve
        filtered_audio = np.fft.irfft(filtered_spec, n=n_samples).astype(np.float32)

        # Soft limiter dinâmico impede que picos isolados de gritos rebaixem sussurros no chunk inteiro
        if getattr(FEATURE_FLAGS, "use_dynamic_soft_limiter", True):
            filtered_audio = VocalSeparator.apply_soft_limiter(filtered_audio, threshold=0.85, ceiling=0.98)
        else:
            max_val = np.max(np.abs(filtered_audio))
            if max_val > 1.0:
                filtered_audio /= max_val

        return filtered_audio

    @classmethod
    def _separate_with_demucs(
        cls,
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate
    ) -> np.ndarray:
        """
        Executa o modelo Demucs para extrair a stem 'vocals'.
        """
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        model_name = getattr(FEATURE_FLAGS, "vocal_separation_model", "htdemucs")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        model = get_model(model_name)
        model.to(device)
        model.eval()

        # Converter para tensor estéreo / mono conforme esperado pelo Demucs
        tensor_audio = torch.from_numpy(audio_data).float().to(device)
        if tensor_audio.ndim == 1:
            tensor_audio = tensor_audio.unsqueeze(0).repeat(2, 1)  # estéreo (2, T)
        elif tensor_audio.shape[0] == 1:
            tensor_audio = tensor_audio.repeat(2, 1)

        # Adicionar dimensão de batch (1, 2, T)
        tensor_audio = tensor_audio.unsqueeze(0)

        with torch.no_grad():
            sources = apply_model(model, tensor_audio, device=device, split=True, progress=False)

        # Fontes do htdemucs: ['drums', 'bass', 'other', 'vocals']
        vocal_idx = model.sources.index("vocals") if "vocals" in model.sources else 3
        vocal_tensor = sources[0, vocal_idx]  # (2, T)

        # Média mono para o Whisper e conversão para numpy float32
        vocal_mono = vocal_tensor.mean(dim=0).cpu().numpy().astype(np.float32)

        # Limpar VRAM imediatamente para liberar para o Whisper
        del model
        del tensor_audio
        del sources
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return vocal_mono
