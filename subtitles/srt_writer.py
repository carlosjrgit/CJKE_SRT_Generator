"""
Escritor atômico de arquivos de legenda SRT com suporte a UTF-8 e validação de permissões.
"""

from pathlib import Path
from typing import Sequence
import logging
import os
import shutil

from core.errors import PermissionError, ValidationError
from subtitles.models import SubtitleBlock
from subtitles.validators import SubtitleValidator

logger = logging.getLogger(__name__)


class SRTWriter:
    """Escreve e persiste legendas SRT de forma segura e atômica."""

    @staticmethod
    def write(
        blocks: Sequence[SubtitleBlock],
        destination_path: str | Path,
        overwrite: bool = True
    ) -> Path:
        dest = Path(destination_path).resolve()
        target_dir = dest.parent

        # 1. Validar permissões de escrita na pasta destino
        if not target_dir.exists():
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                raise PermissionError(f"Não foi possível criar o diretório: {target_dir}", details=str(e))

        # Teste de permissão de escrita
        test_file = target_dir / f".write_test_{os.getpid()}.tmp"
        try:
            test_file.touch()
            test_file.unlink()
        except Exception as e:
            raise PermissionError(
                f"Sem permissão de gravação no diretório: {target_dir}",
                details="Execute o aplicativo com permissões adequadas ou escolha uma pasta com permissão de escrita."
            )

        # 2. Validar integridade dos blocos antes de escrever
        is_valid, errors = SubtitleValidator.validate(blocks)
        if not is_valid:
            logger.warning(f"Avisos na validação de legendas: {errors[:3]}")

        # 3. Gerar arquivo temporário para escrita atômica
        temp_file = dest.with_suffix(".srt.tmp")

        try:
            logger.info(f"Escrevendo {len(blocks)} blocos de legenda em {temp_file.name}...")
            with open(temp_file, "w", encoding="utf-8", newline="\n") as f:
                for block in blocks:
                    f.write(block.to_srt_entry())
                    f.write("\n")

            # 4. Substituição atômica
            if dest.exists() and not overwrite:
                # Gerar nome único caso overwrite seja False
                base = dest.stem
                counter = 1
                while dest.exists():
                    dest = target_dir / f"{base}_{counter}.srt"
                    counter += 1

            # Rename atômico (os.replace é atômico no Windows e Linux)
            os.replace(str(temp_file), str(dest))
            logger.info(f"Arquivo SRT salvo com sucesso em: {dest}")
            return dest

        except Exception as e:
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass
            raise PermissionError(f"Falha ao salvar o arquivo SRT final: {dest}", details=str(e))

    @staticmethod
    def write_debug_reports(
        segments: Sequence,
        destination_path: str | Path
    ) -> None:
        """Gera relatórios JSON de diagnóstico e confiança detalhada."""
        import json
        dest = Path(destination_path).resolve()
        json_file = dest.with_name(f"{dest.stem}_debug_report.json")
        try:
            report_data = {
                "total_segments": len(segments),
                "suspicious_count": sum(1 for s in segments if getattr(s, "is_suspicious", False)),
                "segments": [s.to_dict() if hasattr(s, "to_dict") else str(s) for s in segments],
            }
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(report_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Relatório de diagnóstico JSON salvo em: {json_file}")
        except Exception as e:
            logger.warning(f"Não foi possível salvar o relatório de depuração JSON: {e}")

