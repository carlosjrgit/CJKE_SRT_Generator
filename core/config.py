"""
Configurações globais e presets do CJKE_SRT_Generator v2.
Arquitetura limpa: Áudio cru (16kHz mono) -> Silero VAD v6 -> Kotoba-Whisper v2.0 / Whisper ->
Segmentação morfológica (MeCab) -> (Opcional) Tradução SRT blindada via API.
"""

from dataclasses import dataclass
from pathlib import Path
import os
import sys

# Desativa aviso benigno de symlinks do HuggingFace no Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Mapeamento de idiomas suportados
SUPPORTED_LANGUAGES: dict[str, str] = {
    "ja": "Japonês",
    "zh": "Chinês",
    "ko": "Coreano",
    "en": "Inglês",
}

LANGUAGE_CODES = list(SUPPORTED_LANGUAGES.keys())

# Catálogo oficial de modelos ASR suportados (todos compatíveis com faster-whisper / CTranslate2)
AVAILABLE_ASR_MODELS: dict[str, str] = {
    "kotoba-tech/kotoba-whisper-v2.0-faster": "Kotoba-Whisper v2.0 (Especializado em Japonês)",
    "large-v3-turbo": "Whisper Large-v3-Turbo (Multilíngue Rápido)",
    "large-v3": "Whisper Large-v3 (Multilíngue Máxima Precisão)",
}

# Modelo recomendado automaticamente por idioma
DEFAULT_MODEL_BY_LANG: dict[str, str] = {
    "ja": "kotoba-tech/kotoba-whisper-v2.0-faster",
    "zh": "large-v3-turbo",
    "ko": "large-v3-turbo",
    "en": "large-v3-turbo",
}

# Provedores suportados para tradução SRT blindada via API
TRANSLATION_PROVIDERS: dict[str, dict[str, str]] = {
    "gemini": {
        "label": "Google Gemini API (AI Studio — chave AQ. / AIza)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "default_model": "gemini-3.5-flash-lite",
    },
    "vertex_ai": {
        "label": "Google Vertex AI (Cloud com Billing)",
        "base_url": "https://aiplatform.googleapis.com/v1/publishers/google",
        "default_model": "gemini-3.5-flash-lite",
    },
    "openrouter": {
        "label": "OpenRouter (OpenAI-compatible)",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "google/gemini-3.5-flash-lite",
    },
    "deepseek": {
        "label": "DeepSeek API",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
    },
    "openai": {
        "label": "OpenAI / Compatível Customizado",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
    },
}


def _load_dotenv_simple() -> dict[str, str]:
    """Carrega variáveis simples de um arquivo .env na raiz do projeto, se existir."""
    env_vals: dict[str, str] = {}
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return env_vals
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env_vals[k.strip()] = v.strip().strip('"').strip("'")
    except Exception:
        pass
    return env_vals


_DOTENV = _load_dotenv_simple()


def _env_get(key: str, default: str = "") -> str:
    return os.environ.get(key, _DOTENV.get(key, default))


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
        max_cpl=18,
        max_lines=2,
        max_cps=10.0,
        min_duration_sec=0.8,
        max_duration_sec=6.5,
        punctuation_marks=("。", "！", "？", "?", "!", "\n", "…"),
        secondary_punctuation=("、", "・", "―", "〜", ","),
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
        punctuation_marks=("。", "！", "？", "?", "!", "\n", "…"),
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
    """Configurações do pipeline de áudio e Silero VAD v6."""
    sample_rate: int = 16000
    channels: int = 1
    sample_format: str = "s16le"
    chunk_duration_sec: float = 240.0       # 4 minutos por chunk em streaming
    chunk_overlap_sec: float = 2.0          # 2 segundos de margem de segurança nas bordas
    # Parâmetros calibrados do Silero VAD v6 (ONNX) — alta sensibilidade a sussurros + anti-deriva LSTM
    vad_threshold: float = 0.22             # Sensível a cochichos e sussurros sem capturar ruído morto
    vad_neg_threshold: float = 0.14         # Histerese suave para não cortar finais de frase sussurrados
    min_speech_duration_ms: int = 200       # Preserva falas curtas (うん, はい, 待って, ダメ)
    min_silence_duration_ms: int = 350      # Separa turnos de diálogo naturalmente
    speech_pad_ms: int = 250                # Margem nas pontas para ataques consonantais
    max_speech_duration_s: float = 12.0     # Teto ideal para Kotoba-Whisper v2.0 (evita truncamento/gagueira >15s)
    merge_gap_sec: float = 0.25             # Agrupa micro-rajadas próximas em turnos naturais
    max_merged_window_sec: float = 11.0     # Mantém janelas curtas com alta precisão temporal
    # Proteção anti-saturação do LSTM do Silero v6 e ganho local exclusivo da cópia do VAD (ASR recebe áudio cru)
    vad_lstm_reset_sec: float = 15.0        # Reseta estado (h, c) do LSTM a cada 15s (evita cegueira em chunks longos)
    vad_lstm_overlap_sec: float = 5.0       # Sobreposição com max-pooling entre sub-janelas do VAD
    vad_whisper_boost_target_db: float = -24.0  # Alvo RMS suave aplicado APENAS na cópia enviada ao VAD
    vad_whisper_boost_max_db: float = 10.0      # Ganho máximo (+10 dB) para sussurros sem estourar chiado
    vad_whisper_boost_floor_db: float = -50.0   # Silêncio real abaixo de -50 dB nunca recebe ganho


@dataclass
class PipelineFeatureFlags:
    """
    Feature flags da Arquitetura v2 (limpa e previsível).
    Desativa por padrão heurísticas legadas que distorciam o áudio ou fabricavam alucinações.
    """
    # Núcleo ASR v2
    use_silero_vad_segmentation: bool = True         # Silero VAD v6 ONNX antes do ASR (padrão v2)
    condition_on_previous_text: bool = False         # Evita loops em cascata no Whisper/Kotoba
    use_hotwords: bool = False                       # False = impede vazamento literal de hotwords em silêncio

    # Pré-processamento de áudio (áudio cru limpo por padrão para preservar no_speech_prob real)
    use_vocal_separation: bool = False               # Separação vocal por IA (Demucs) — apenas se houver BGM pesado
    vocal_separation_model: str = "htdemucs"
    use_vocal_enhancer: bool = False                 # False = sem dynaudnorm/EQ destrutivo no áudio cru
    use_mechanical_hum_suppression: bool = False     # False = opcional apenas para áudio com zumbido contínuo
    use_dynamic_soft_limiter: bool = False

    # Filtros limpos e pós-processamento
    include_non_lexical_vocalizations: bool = False  # False = descarta gemidos/respirações puras, preserva fala fundida
    use_repetition_guard: bool = True
    use_microsegment_guard: bool = True
    use_overlap_resolver: bool = True
    preserve_overlapping_dialogue: bool = True       # Preserva falas simultâneas distintas em formato de diálogo
    filter_background_announcements: bool = True     # Filtra anúncios formais distantes de trem/metrô
    use_confidence_analysis: bool = True
    debug_dump_json: bool = True

    # Limites físicos de validação de microsegmentos
    content_profile: str = "jav"
    max_chars_per_sec: float = 22.0
    min_valid_segment_duration: float = 0.22

    # Tradução SRT Blindada via API (opcional)
    enable_api_translation: bool = False
    translation_target_lang: str = "pt-BR"
    translation_provider: str = _env_get("TRANSLATION_PROVIDER", "gemini")
    translation_api_base_url: str = _env_get("TRANSLATION_API_BASE_URL", "")
    translation_api_key: str = _env_get("TRANSLATION_API_KEY", "")
    translation_model: str = _env_get("TRANSLATION_MODEL", "")
    translation_batch_size: int = 45
    translation_inter_batch_delay_sec: float = 2.0

    @property
    def is_jav_profile(self) -> bool:
        return self.content_profile.lower() == "jav"


@dataclass
class AppConfig:
    """Diretórios e caminhos persistentes do aplicativo."""
    app_name: str = "CJKE_SRT_Generator"
    app_version: str = "2.2.0"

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
