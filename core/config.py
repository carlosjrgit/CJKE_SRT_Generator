"""
Configurações globais e presets do Gerador de Legendas SRT.
"""

from dataclasses import dataclass, field
from pathlib import Path
import os
import sys

# Desativa aviso benigno de symlinks do HuggingFace no Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Mapeamento de idiomas suportados
SUPPORTED_LANGUAGES = {
    "ja": "Japonês",
    "zh": "Chinês",
    "ko": "Coreano",
    "en": "Inglês",
}

LANGUAGE_CODES = list(SUPPORTED_LANGUAGES.keys())


@dataclass(frozen=True)
class LanguageConfig:
    """Configurações de formatação e limites por idioma."""
    code: str
    name: str
    max_cpl: int  # Caracteres máximos por linha
    max_lines: int  # Linhas máximas por legenda (geralmente 2)
    max_cps: float  # Caracteres por segundo máximos para conforto de leitura
    min_duration_sec: float  # Duração mínima para qualquer legenda
    max_duration_sec: float  # Duração máxima para uma única legenda
    punctuation_marks: tuple[str, ...]  # Pontuação primária para quebra
    secondary_punctuation: tuple[str, ...]  # Pontuação secundária para quebra
    is_cjk: bool  # Indica se é idioma sem espaços como Japonês/Chinês


LANGUAGE_PRESETS: dict[str, LanguageConfig] = {
    "en": LanguageConfig(
        code="en",
        name="Inglês",
        max_cpl=40,
        max_lines=2,
        max_cps=21.0,
        min_duration_sec=0.8,
        max_duration_sec=7.0,
        punctuation_marks=(".", "!", "?", "\n"),
        secondary_punctuation=(",", ";", ":", "-", "—"),
        is_cjk=False,
    ),
    "ja": LanguageConfig(
        code="ja",
        name="Japonês",
        max_cpl=16,
        max_lines=2,
        max_cps=10.0,
        min_duration_sec=0.8,
        max_duration_sec=6.5,
        punctuation_marks=("。", "！", "？", "\n", "…"),
        secondary_punctuation=("、", "・", "―", "〜"),
        is_cjk=True,
    ),
    "zh": LanguageConfig(
        code="zh",
        name="Chinês",
        max_cpl=18,
        max_lines=2,
        max_cps=10.0,
        min_duration_sec=0.8,
        max_duration_sec=6.5,
        punctuation_marks=("。", "！", "？", "\n", "…"),
        secondary_punctuation=("，", "、", "；", "："),
        is_cjk=True,
    ),
    "ko": LanguageConfig(
        code="ko",
        name="Coreano",
        max_cpl=28,
        max_lines=2,
        max_cps=14.0,
        min_duration_sec=0.8,
        max_duration_sec=6.5,
        punctuation_marks=(".", "!", "?", "\n", "…"),
        secondary_punctuation=(",", ";", ":", "~"),
        is_cjk=False,
    ),
}


@dataclass
class AudioProcessingConfig:
    """Configurações do pipeline de áudio."""
    sample_rate: int = 16000
    channels: int = 1
    sample_format: str = "s16le"
    chunk_duration_sec: float = 240.0  # 4 minutos por chunk
    chunk_overlap_sec: float = 2.0     # 2 segundos de margem de segurança
    min_silence_duration_ms: int = 500
    speech_pad_ms: int = 500
    vad_threshold: float = 0.20        # Limiar suave para não cortar sussurros ou falas com BGM
    retry_padding_sec: float = 0.30
    adaptive_vad_min: float = 0.12
    adaptive_vad_max: float = 0.30


@dataclass
class PipelineFeatureFlags:
    """Feature flags modulares para controle das camadas da pipeline."""
    content_profile: str = "jav"                     # "jav" (sintonia fina JAV) ou "general" (padrão CJKE)
    use_vad: bool = False                            # False = desativa corte de áudio prévio do VAD, garantindo que o Whisper ouça 100% do vídeo
    use_adaptive_audio_profile: bool = True
    use_adaptive_vad: bool = True
    use_spectral_analysis: bool = True               # Análise de espectrograma, formantes vocais, respiração e zumbido mecânico
    use_vocal_enhancer: bool = True                  # Pré-realce, soft limiter e normalização dinâmica de formantes vocais
    use_mechanical_hum_suppression: bool = True      # Atenuação adaptativa de zumbidos estacionários (vibradores/motores)
    use_dynamic_soft_limiter: bool = True            # Protege sussurros de serem esmagados por picos súbitos de gritos no chunk
    use_vocal_separation: bool = False               # Separação vocal por IA (Demucs) se disponível
    vocal_separation_model: str = "htdemucs"         # Modelo do Demucs para separação
    use_speech_gate: bool = True
    use_repetition_guard: bool = True
    use_microsegment_guard: bool = True
    use_overlap_resolver: bool = True
    preserve_overlapping_dialogue: bool = True       # Preserva falas simultâneas distintas de 2+ participantes em vez de descartar
    filter_background_announcements: bool = True     # Filtra anúncios formais distantes de trem/metrô/TV com baixo SNR
    reset_context_after_hallucination: bool = True
    include_non_lexical_vocalizations: bool = False  # False = descarta gemidos/respirações puras sem fala, preservando fusão com fala real
    use_confidence_analysis: bool = True
    use_second_pass: bool = True
    use_coverage_recovery: bool = True
    use_secondary_precision_model: bool = False
    secondary_model_name: str = "large-v3"
    condition_on_previous_text: bool = False
    quality_preset: str = "balanced"                 # "fast", "balanced", "max_precision"
    use_japanese_validation: bool = True
    use_local_llm: bool = True
    use_whisperx: bool = False
    use_diarization: bool = False
    debug_dump_json: bool = True
    max_chars_per_sec: float = 22.0                  # Limite físico relaxado para falas rápidas do japonês
    min_valid_segment_duration: float = 0.25         # Duração mínima para segmentos de fala válidos
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    @property
    def is_jav_profile(self) -> bool:
        return self.content_profile.lower() == "jav"



@dataclass
class AppConfig:
    """Diretórios e caminhos persistentes do aplicativo."""
    app_name: str = "CJKE_SRT_Generator"
    app_version: str = "1.0.0"
    
    @property
    def base_data_dir(self) -> Path:
        if sys.platform == "win32":
            local_appdata = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
            path = Path(local_appdata) / self.app_name
        else:
            path = Path.home() / ".config" / self.app_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def jobs_dir(self) -> Path:
        p = self.base_data_dir / "jobs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def logs_dir(self) -> Path:
        p = self.base_data_dir / "logs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_cache_dir(self) -> Path:
        p = self.base_data_dir / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_asset_path(self, relative_path: str | Path) -> Path:
        """Retorna o caminho absoluto para um asset empacotado (PyInstaller) ou em desenvolvimento."""
        rel = Path(relative_path)
        # Se congelado via PyInstaller
        if getattr(sys, "frozen", False):
            base_dir = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
            candidates = [
                base_dir / rel,
                base_dir / "_internal" / rel,
                Path(sys.executable).parent / rel,
                Path(sys.executable).parent / "_internal" / rel,
            ]
            for c in candidates:
                if c.exists():
                    return c
        # Em desenvolvimento local
        workspace_root = Path(__file__).resolve().parent.parent
        local_candidates = [
            workspace_root / rel,
            workspace_root / "ui" / rel,
            workspace_root / "ui" / "assets" / rel,
            workspace_root / "ui" / "assets" / rel.name,
        ]
        for lc in local_candidates:
            if lc.exists():
                return lc
        return workspace_root / rel


# Instâncias globais padrão
CONFIG = AppConfig()
AUDIO_CONFIG = AudioProcessingConfig()
FEATURE_FLAGS = PipelineFeatureFlags()
