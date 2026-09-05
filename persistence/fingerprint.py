"""
Identificador ultrarrápido e seguro de arquivos de mídia (Fast Fingerprint).
Permite associar checkpoints a vídeos de até 1 TB instantaneamente (< 50ms) sem ler o arquivo inteiro.
"""

from pathlib import Path
import hashlib
import logging

logger = logging.getLogger(__name__)

# Tamanho dos blocos de cabeçalho e rodapé lidos para o hash rápido (2 MB cada)
SAMPLE_BLOCK_SIZE = 2 * 1024 * 1024


class VideoFingerprint:
    """Calcula uma assinatura única e instantânea para qualquer arquivo de vídeo."""

    @staticmethod
    def calculate(file_path: str | Path, duration_sec: float = 0.0) -> str:
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")

        stat = path.stat()
        file_size = stat.st_size
        mtime = stat.st_mtime

        hasher = hashlib.sha256()

        # 1. Metadados básicos essenciais
        meta_str = f"{path.name}:{file_size}:{mtime}:{duration_sec:.2f}"
        hasher.update(meta_str.encode("utf-8"))

        # 2. Ler cabeçalho (primeiros 2MB)
        try:
            with open(path, "rb") as f:
                head_bytes = f.read(SAMPLE_BLOCK_SIZE)
                hasher.update(head_bytes)

                # 3. Ler rodapé (últimos 2MB) se o arquivo for suficientemente grande
                if file_size > (SAMPLE_BLOCK_SIZE * 2):
                    f.seek(file_size - SAMPLE_BLOCK_SIZE)
                    tail_bytes = f.read(SAMPLE_BLOCK_SIZE)
                    hasher.update(tail_bytes)
        except Exception as e:
            logger.warning(f"Não foi possível ler amostras de bytes para fingerprint de {path.name}: {e}")

        fingerprint = hasher.hexdigest()[:32]
        logger.debug(f"Fingerprint gerado para {path.name}: {fingerprint}")
        return fingerprint
