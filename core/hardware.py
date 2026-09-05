"""
Módulo de detecção e diagnóstico de hardware (GPU NVIDIA/CUDA e CPU).
"""

from dataclasses import dataclass
import logging
import os
import subprocess
import sys

from pathlib import Path

logger = logging.getLogger(__name__)


def setup_cuda_dll_paths() -> list[str]:
    """
    Localiza e adiciona diretórios de DLLs do CUDA (nvidia-cublas, nvidia-cudnn, etc.)
    ao processo do Windows para garantir que o CTranslate2 carregue cublas64_12.dll e cudnn.
    """
    added_paths: list[str] = []
    if sys.platform != "win32":
        return added_paths

    # 1. Se estiver rodando como executável congelado (PyInstaller)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        meipass = Path(getattr(sys, "_MEIPASS", exe_dir))
        for base in (meipass, exe_dir):
            if base.exists():
                candidate_dirs = [base] + list(base.glob("nvidia/*/bin")) + list(base.glob("*/bin"))
                for d in candidate_dirs:
                    if d.is_dir():
                        p_str = str(d)
                        try:
                            os.add_dll_directory(p_str)
                            added_paths.append(p_str)
                        except Exception:
                            pass
                        if p_str not in os.environ.get("PATH", ""):
                            os.environ["PATH"] = p_str + os.pathsep + os.environ["PATH"]

    # 2. Procurar nas pastas site-packages/nvidia/*/bin (desenvolvimento / script)
    site_packages = [Path(p) for p in sys.path if "site-packages" in p]
    for sp in site_packages:
        nvidia_dir = sp / "nvidia"
        if nvidia_dir.exists():
            for bin_dir in nvidia_dir.glob("*/bin"):
                if bin_dir.is_dir():
                    path_str = str(bin_dir)
                    try:
                        os.add_dll_directory(path_str)
                        added_paths.append(path_str)
                    except Exception:
                        pass
                    if path_str not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = path_str + os.pathsep + os.environ["PATH"]

    if added_paths:
        logger.debug(f"Diretórios de DLLs CUDA adicionados: {len(added_paths)} pastas.")
    return added_paths


# Executa o registro de DLLs ao importar o módulo
setup_cuda_dll_paths()


@dataclass
class HardwareInfo:
    """Informações estruturadas sobre o hardware de processamento."""
    device: str  # "cuda" ou "cpu"
    device_name: str  # ex: "NVIDIA GeForce GTX 1050 Ti" ou "Intel Core i7..."
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    recommended_compute_type: str = "float16"
    cpu_threads: int = 4
    cuda_available: bool = False
    details: str = ""


class HardwareDetector:
    """Detecta GPU/CUDA e configurações ideais de computação."""

    @staticmethod
    def detect() -> HardwareInfo:
        # Garantir que as DLLs CUDA estejam visíveis antes de inicializar o CTranslate2
        setup_cuda_dll_paths()

        cpu_count = os.cpu_count() or 4
        # Reservar 1 thread para manter a interface e o sistema operacionais fluidos
        recommended_cpu_threads = max(1, min(8, cpu_count - 1))

        # Tentar detecção via CTranslate2 primeiro
        try:
            import ctranslate2
            cuda_count = ctranslate2.get_cuda_device_count()
            if cuda_count > 0:
                gpu_name, vram_total, vram_free = HardwareDetector._query_nvidia_smi()
                
                # Detectar tipos de computação suportados pela arquitetura da GPU
                supported_types = set()
                try:
                    supported_types = ctranslate2.get_supported_compute_types("cuda")
                except Exception:
                    pass

                # Escolher a melhor precisão disponível para a GPU:
                # - float16 para GPUs modernas (RTX 20/30/40, GTX 1660)
                # - int8_float32 / int8 para GPUs Pascal (GTX 1050 Ti, 1060, 1070, 1080)
                if "float16" in supported_types:
                    compute_type = "float16"
                elif "int8_float32" in supported_types:
                    compute_type = "int8_float32"
                elif "int8" in supported_types:
                    compute_type = "int8"
                elif "float32" in supported_types:
                    compute_type = "float32"
                else:
                    compute_type = "int8_float32"

                return HardwareInfo(
                    device="cuda",
                    device_name=gpu_name or "NVIDIA GPU (CUDA)",
                    vram_total_mb=vram_total,
                    vram_free_mb=vram_free,
                    recommended_compute_type=compute_type,
                    cpu_threads=recommended_cpu_threads,
                    cuda_available=True,
                    details=f"CUDA ativo ({gpu_name or 'NVIDIA GPU'} - {compute_type.upper()}), {vram_free}MB livres de {vram_total}MB VRAM.",
                )
        except Exception as e:
            logger.warning(f"Detecção CTranslate2 falhou: {e}. Tentando fallback...")

        # Detecção de CPU
        return HardwareInfo(
            device="cpu",
            device_name=f"CPU ({cpu_count} núcleos lógicos)",
            vram_total_mb=0,
            vram_free_mb=0,
            recommended_compute_type="int8",
            cpu_threads=recommended_cpu_threads,
            cuda_available=False,
            details=f"Processamento por CPU configurado com {recommended_cpu_threads} threads (quantização int8).",
        )

    @staticmethod
    def _query_nvidia_smi() -> tuple[str, int, int]:
        """Consulta nvidia-smi para obter nome exato e VRAM sem travar a interface."""
        try:
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.CREATE_NO_WINDOW

            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                creationflags=creationflags,
            )
            if res.returncode == 0 and res.stdout.strip():
                line = res.stdout.strip().split("\n")[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    name = parts[0]
                    total_mb = int(float(parts[1]))
                    free_mb = int(float(parts[2]))
                    return name, total_mb, free_mb
        except Exception as err:
            logger.debug(f"nvidia-smi não respondeu: {err}")
        return "", 0, 0
