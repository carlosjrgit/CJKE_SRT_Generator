"""
Módulo de Separação Vocal por IA e Pré-Realce Acústico.
Suporta integração modular com Demucs (Meta AI) para extração de stems vocais
e fallback para filtragem espectral passa-faixa com ênfase vocal nativa em NumPy.
"""

from pathlib import Path
import logging
import shutil
import subprocess
import sys
import numpy as np

from core.config import AUDIO_CONFIG, FEATURE_FLAGS

logger = logging.getLogger(__name__)


class VocalSeparator:
    """
    Gerencia a remoção de trilha sonora / BGM para alimentar o Whisper
    apenas com as vozes isoladas e límpidas.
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
        Processa o áudio aplicando separação vocal por IA (Demucs) se habilitada/disponível,
        ou realce espectral passa-faixa nativo.
        """
        if len(audio_data) == 0:
            return audio_data

        should_separate = use_ai_separation if use_ai_separation is not None else FEATURE_FLAGS.use_vocal_separation

        if should_separate and cls.is_demucs_available():
            try:
                logger.info("[VOCAL SEPARATOR] Aplicando separação vocal via Demucs na GPU/CPU...")
                return cls._separate_with_demucs(audio_data, sample_rate)
            except Exception as e:
                logger.warning(f"[VOCAL SEPARATOR] Demucs falhou, usando realce espectral nativo: {e}")

        # Se Demucs não estiver ativo ou disponível, usar realce espectral passa-faixa nativo
        if FEATURE_FLAGS.use_vocal_enhancer:
            return cls.apply_vocal_bandpass_filter(audio_data, sample_rate)

        return audio_data

    @staticmethod
    def apply_vocal_bandpass_filter(
        audio_data: np.ndarray,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        low_cut: float = 120.0,
        high_cut: float = 6500.0,
        boost_vocal_band: bool = True,
    ) -> np.ndarray:
        """
        Filtro espectral via RFFT em NumPy que atenua subgraves de música (< 120Hz)
        e chiados de alta frequência (> 6500Hz), aplicando ganho suave na faixa de fala (300Hz - 3500Hz).
        """
        if len(audio_data) < 128:
            return audio_data

        n_samples = len(audio_data)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        spec = np.fft.rfft(audio_data)

        # Máscara de corte suave nas extremidades (atenuação de graves e agudos extremos)
        gain_curve = np.ones_like(freqs, dtype=np.float32)

        # Atenuação suave abaixo de low_cut
        low_mask = freqs < low_cut
        gain_curve[low_mask] = np.clip(freqs[low_mask] / max(1.0, low_cut), 0.05, 1.0)

        # Atenuação suave acima de high_cut
        high_mask = freqs > high_cut
        gain_curve[high_mask] = np.clip(1.0 - ((freqs[high_mask] - high_cut) / 2000.0), 0.05, 1.0)

        # Ganho leve na faixa das formantes vocais (300Hz - 3500Hz) para destacar sussurros
        if boost_vocal_band:
            vocal_mask = (freqs >= 300.0) & (freqs <= 3500.0)
            gain_curve[vocal_mask] *= 1.35

        filtered_spec = spec * gain_curve
        filtered_audio = np.fft.irfft(filtered_spec, n=n_samples).astype(np.float32)

        # Prevenir clipping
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
