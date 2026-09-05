"""
Análise e inspeção profunda de arquivos de vídeo e áudio via FFprobe.
"""

from dataclasses import dataclass, field
from pathlib import Path
import json
import logging
import os
import subprocess
import sys

from core.errors import FFmpegNotFoundError, MediaProbeError, NoAudioTrackError

logger = logging.getLogger(__name__)


def _get_creation_flags() -> int:
    """Retorna flags para evitar que janelas de console pisquem no Windows."""
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


def check_ffmpeg_installed() -> tuple[bool, str]:
    """Verifica se FFmpeg e FFprobe estão disponíveis no sistema."""
    try:
        res = subprocess.run(
            ["ffprobe", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=_get_creation_flags(),
        )
        if res.returncode == 0:
            first_line = res.stdout.splitlines()[0] if res.stdout else "FFprobe OK"
            return True, first_line
    except FileNotFoundError:
        return False, "Binário 'ffprobe' não foi encontrado no PATH do sistema."
    except Exception as e:
        return False, f"Erro ao verificar FFprobe: {e}"
    return False, "FFprobe retornou código diferente de zero."


@dataclass
class AudioTrackInfo:
    """Metadados de uma faixa de áudio específica do container."""
    stream_index: int  # Índice global do stream no FFmpeg
    audio_index: int   # Índice relativo de áudio (0 para 0:a:0, 1 para 0:a:1)
    codec: str
    channels: int
    channel_layout: str
    sample_rate: int
    language: str
    title: str
    bitrate: int
    is_default: bool = False

    @property
    def display_name(self) -> str:
        """Rótulo claro para exibição na interface."""
        lang_str = self.language.upper() if self.language and self.language != "und" else "Idioma não especificado"
        layout_str = self.channel_layout if self.channel_layout else f"{self.channels} canais"
        title_str = f" ({self.title})" if self.title else ""
        return f"Faixa {self.audio_index + 1}: {lang_str}{title_str} — {self.codec.upper()} {layout_str} — {self.sample_rate}Hz"


@dataclass
class MediaInfo:
    """Informações completas do arquivo de mídia analisado."""
    file_path: Path
    duration_sec: float
    file_size_bytes: int
    format_name: str
    video_codec: str
    audio_tracks: list[AudioTrackInfo] = field(default_factory=list)

    @property
    def has_audio(self) -> bool:
        return len(self.audio_tracks) > 0

    @property
    def formatted_duration(self) -> str:
        """Formata a duração em HH:MM:SS."""
        total_seconds = int(self.duration_sec)
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    @property
    def formatted_size(self) -> str:
        """Formata o tamanho em MB ou GB."""
        size_gb = self.file_size_bytes / (1024 ** 3)
        if size_gb >= 1.0:
            return f"{size_gb:.2f} GB"
        size_mb = self.file_size_bytes / (1024 ** 2)
        return f"{size_mb:.1f} MB"


class MediaAnalyzer:
    """Executa a análise de arquivos de vídeo e áudio utilizando FFprobe."""

    @staticmethod
    def analyze(file_path: str | Path) -> MediaInfo:
        path = Path(file_path).resolve()
        if not path.is_file():
            raise MediaProbeError(f"Arquivo não encontrado: {path}")

        file_size = path.stat().st_size
        if file_size == 0:
            raise MediaProbeError(f"Arquivo vazio (0 bytes): {path}")

        is_installed, version_info = check_ffmpeg_installed()
        if not is_installed:
            raise FFmpegNotFoundError(
                "FFmpeg/FFprobe não foi detectado no sistema.",
                details="Instale o FFmpeg e certifique-se de adicioná-lo às variáveis de ambiente (PATH)."
            )

        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path)
        ]

        logger.info(f"Analisando arquivo via FFprobe: {path.name}")
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                creationflags=_get_creation_flags(),
            )
        except Exception as e:
            raise MediaProbeError(f"Falha ao executar FFprobe: {e}")

        if res.returncode != 0:
            raise MediaProbeError(f"FFprobe falhou ao ler o arquivo {path.name}", details=res.stderr)

        try:
            data = json.loads(res.stdout)
        except json.JSONDecodeError as e:
            raise MediaProbeError("Resposta do FFprobe não pôde ser interpretada como JSON.", details=str(e))

        format_info = data.get("format", {})
        streams = data.get("streams", [])

        # Extração da duração
        duration_sec = 0.0
        if "duration" in format_info:
            try:
                duration_sec = float(format_info["duration"])
            except (ValueError, TypeError):
                pass

        format_name = format_info.get("format_long_name") or format_info.get("format_name", "Desconhecido")
        video_codec = "Sem vídeo"
        audio_tracks: list[AudioTrackInfo] = []

        audio_counter = 0
        for stream in streams:
            codec_type = stream.get("codec_type")
            if codec_type == "video" and video_codec == "Sem vídeo":
                video_codec = stream.get("codec_name", "Desconhecido").upper()
                if duration_sec == 0.0 and "duration" in stream:
                    try:
                        duration_sec = float(stream["duration"])
                    except (ValueError, TypeError):
                        pass

            elif codec_type == "audio":
                tags = stream.get("tags", {}) or {}
                # Buscar idioma em chaves comuns de tags
                lang = tags.get("language") or tags.get("LANGUAGE") or tags.get("lang") or "und"
                title = tags.get("title") or tags.get("TITLE") or ""
                disposition = stream.get("disposition", {}) or {}
                is_default = bool(disposition.get("default", 0))

                channels = int(stream.get("channels", 2))
                channel_layout = stream.get("channel_layout", f"{channels} canais")
                sample_rate = int(stream.get("sample_rate", 48000))
                codec_name = stream.get("codec_name", "pcm").lower()
                bitrate = int(stream.get("bit_rate", 0)) if stream.get("bit_rate") else 0

                track_info = AudioTrackInfo(
                    stream_index=int(stream.get("index", audio_counter)),
                    audio_index=audio_counter,
                    codec=codec_name,
                    channels=channels,
                    channel_layout=channel_layout,
                    sample_rate=sample_rate,
                    language=lang,
                    title=title,
                    bitrate=bitrate,
                    is_default=is_default,
                )
                audio_tracks.append(track_info)
                audio_counter += 1

                if duration_sec == 0.0 and "duration" in stream:
                    try:
                        duration_sec = float(stream["duration"])
                    except (ValueError, TypeError):
                        pass

        if not audio_tracks:
            raise NoAudioTrackError(f"O arquivo {path.name} não possui nenhuma faixa de áudio para transcrição.")

        logger.info(f"Análise concluída: {len(audio_tracks)} faixa(s) de áudio, duração: {duration_sec:.2f}s")
        return MediaInfo(
            file_path=path,
            duration_sec=duration_sec,
            file_size_bytes=file_size,
            format_name=format_name,
            video_codec=video_codec,
            audio_tracks=audio_tracks,
        )
