"""
Decodificação de áudio streaming e progressiva via FFmpeg sem gerar arquivos WAV intermediários gigantes.
"""

from pathlib import Path
import logging
import re
import subprocess
import sys
import numpy as np

from core.errors import AudioExtractionError
from core.config import AUDIO_CONFIG

logger = logging.getLogger(__name__)


def _get_creation_flags() -> int:
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


class AudioExtractor:
    """Extrai trechos de áudio sob demanda diretamente em memória para o modelo ASR."""

    @staticmethod
    def extract_chunk_to_numpy(
        video_path: str | Path,
        start_sec: float,
        end_sec: float,
        audio_track_index: int = 0,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
    ) -> np.ndarray:
        """
        Decodifica um intervalo [start_sec, end_sec] de uma faixa de áudio específica
        e retorna um array NumPy float32 normalizado (-1.0 a 1.0) a 16kHz mono.
        """
        path = Path(video_path).resolve()
        duration = max(0.0, end_sec - start_sec)
        if duration <= 0.0:
            return np.empty(0, dtype=np.float32)

        # Fast input seeking com precisão milimétrica de amostra (-accurate_seek)
        # No perfil JAV: janela rápida de dynaudnorm (150ms) acompanha transições abruptas
        # entre sussurros e gritos sem esmagar falas baixas, preservando registro grave masculino (>=80Hz).
        from core.config import FEATURE_FLAGS
        if getattr(FEATURE_FLAGS, "use_vocal_enhancer", False):
            if getattr(FEATURE_FLAGS, "is_jav_profile", False):
                audio_filter = "highpass=f=80,lowpass=f=7200,dynaudnorm=f=150:g=11:p=0.90:m=12.0:s=12"
            else:
                audio_filter = "highpass=f=80,lowpass=f=7500,dynaudnorm=p=0.9:s=15"
        else:
            audio_filter = "highpass=f=80"

        cmd = [
            "ffmpeg",
            "-v", "error",
            "-accurate_seek",
            "-ss", f"{start_sec:.3f}",
            "-to", f"{end_sec:.3f}",
            "-i", str(path),
            "-vn",
            "-map", f"0:a:{audio_track_index}",
            "-af", audio_filter,
            "-ac", str(AUDIO_CONFIG.channels),
            "-ar", str(sample_rate),
            "-f", "s16le",
            "pipe:1"
        ]

        logger.debug(f"Decodificando áudio: {start_sec:.1f}s a {end_sec:.1f}s (duração: {duration:.1f}s)")
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_get_creation_flags(),
            )
            raw_pcm, stderr_data = process.communicate()
        except Exception as e:
            raise AudioExtractionError(f"Falha ao iniciar processo FFmpeg: {e}")

        if process.returncode != 0 and len(raw_pcm) == 0:
            err_msg = stderr_data.decode("utf-8", errors="replace") if stderr_data else "Erro desconhecido"
            raise AudioExtractionError(
                f"FFmpeg falhou ao extrair áudio no trecho {start_sec:.1f}s – {end_sec:.1f}s.",
                details=err_msg
            )

        if len(raw_pcm) == 0:
            logger.warning(f"Trecho de áudio vazio retornado pelo FFmpeg ({start_sec:.1f}s - {end_sec:.1f}s).")
            return np.empty(0, dtype=np.float32)

        # Converter PCM int16 bruto para float32 no intervalo [-1.0, 1.0]
        audio_int16 = np.frombuffer(raw_pcm, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0

        return audio_float32

    @staticmethod
    def find_silence_boundaries(
        video_path: str | Path,
        search_start_sec: float,
        search_duration_sec: float = 60.0,
        audio_track_index: int = 0,
        noise_threshold_db: float = -35.0,
        min_silence_sec: float = 0.4,
    ) -> list[tuple[float, float]]:
        """
        Usa o filtro silencedetect do FFmpeg para encontrar intervalos de silêncio
        em uma janela de busca, permitindo cortes perfeitos de chunks.
        Retorna lista de tuplas (silence_start, silence_end) em segundos absolutos.
        """
        path = Path(video_path).resolve()
        search_end = search_start_sec + search_duration_sec

        cmd = [
            "ffmpeg",
            "-v", "info",
            "-accurate_seek",
            "-ss", f"{search_start_sec:.3f}",
            "-to", f"{search_end:.3f}",
            "-i", str(path),
            "-vn",
            "-map", f"0:a:{audio_track_index}",
            "-af", f"silencedetect=n={noise_threshold_db}dB:d={min_silence_sec}",
            "-f", "null",
            "-"
        ]

        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=20,
                creationflags=_get_creation_flags(),
            )
            stderr_out = res.stderr or ""
            
            silence_ranges: list[tuple[float, float]] = []
            curr_start: float | None = None

            for line in stderr_out.splitlines():
                if "silence_start:" in line:
                    match = re.search(r"silence_start:\s*([0-9.]+)", line)
                    if match:
                        rel_time = float(match.group(1))
                        curr_start = search_start_sec + rel_time
                elif "silence_end:" in line and curr_start is not None:
                    match = re.search(r"silence_end:\s*([0-9.]+)", line)
                    if match:
                        rel_time = float(match.group(1))
                        abs_end = search_start_sec + rel_time
                        silence_ranges.append((curr_start, abs_end))
                        curr_start = None

            return silence_ranges
        except Exception as e:
            logger.debug(f"Detecção de silêncio FFmpeg não disponível para este trecho: {e}")
            return []
