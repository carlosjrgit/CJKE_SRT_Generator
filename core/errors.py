"""
Hierarquia de exceções personalizadas para o Gerador de Legendas SRT.
"""


class GeradorSRTError(Exception):
    """Exceção base para todos os erros da aplicação."""
    def __init__(self, message: str, details: str = ""):
        super().__init__(message)
        self.message = message
        self.details = details

    def __str__(self) -> str:
        if self.details:
            return f"{self.message}\nDetalhes: {self.details}"
        return self.message


class FFmpegNotFoundError(GeradorSRTError):
    """Lançado quando FFmpeg ou FFprobe não estão instalados ou acessíveis no PATH."""
    pass


class MediaProbeError(GeradorSRTError):
    """Lançado quando a análise do arquivo de vídeo falha."""
    pass


class NoAudioTrackError(GeradorSRTError):
    """Lançado quando o vídeo não contém nenhuma faixa de áudio utilizável."""
    pass


class AudioExtractionError(GeradorSRTError):
    """Lançado quando a decodificação ou leitura de áudio pelo FFmpeg falha."""
    pass


class TranscriptionError(GeradorSRTError):
    """Lançado quando o mecanismo ASR (Whisper) falha durante a inferência."""
    pass


class HardwareError(GeradorSRTError):
    """Lançado em problemas de alocação de GPU, VRAM ou incompatibilidade CUDA."""
    pass


class CheckpointCorruptedError(GeradorSRTError):
    """Lançado quando o arquivo de checkpoint está corrompido ou ilegível."""
    pass


class DiskSpaceError(GeradorSRTError):
    """Lançado quando o espaço livre em disco é insuficiente."""
    pass


class PermissionError(GeradorSRTError):
    """Lançado quando não há permissão para ler o vídeo ou gravar o SRT."""
    pass


class ValidationError(GeradorSRTError):
    """Lançado quando a validação estrutural do SRT falha."""
    pass
