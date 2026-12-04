"""
Janela principal (MainWindow) da aplicação desktop CJKE_SRT_Generator em PySide6.
Interface moderna, minimalista e técnica (Flat Design System).
"""

from pathlib import Path
import logging
import os
import subprocess
import sys

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QFileDialog, QComboBox, QMessageBox,
    QFrame, QSizePolicy, QTabWidget, QScrollArea, QCheckBox
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon, QPixmap, QDragEnterEvent, QDropEvent

from core.config import (
    SUPPORTED_LANGUAGES,
    AVAILABLE_ASR_MODELS,
    DEFAULT_MODEL_BY_LANG,
    TRANSLATION_PROVIDERS,
    CONFIG,
    FEATURE_FLAGS,
)
from core.hardware import HardwareDetector, HardwareInfo
from core.logging_setup import LogEmitter
from media.probe import MediaAnalyzer, MediaInfo
from persistence.fingerprint import VideoFingerprint
from persistence.checkpoint_mgr import CheckpointManager
from translation.api_translator import TranslationConfig
from ui.theme import (
    DARK_THEME_QSS, COLOR_ACCENT, COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY, COLOR_BORDER_SUBTLE
)
from ui.widgets.track_selector import AudioTrackSelector
from ui.widgets.progress_card import ProgressCard
from ui.widgets.log_dialog import LogViewerDialog
from ui.worker import TranscriptionWorker, SRTTranslationWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Interface gráfica desktop principal com PySide6 e Design System Flat/Dark."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{CONFIG.app_name} v{CONFIG.app_version} — Transcrição de Vídeo para Legendas SRT")
        self.resize(980, 760)
        self.setMinimumSize(880, 700)
        self.setStyleSheet(DARK_THEME_QSS)
        self.setAcceptDrops(True)

        # Configurar ícone da aplicação se disponível
        logo_path = CONFIG.get_asset_path("ui/assets/logo.jpg")
        if logo_path.exists():
            self.setWindowIcon(QIcon(str(logo_path)))

        self.current_media_info: MediaInfo | None = None
        self.current_fingerprint: str | None = None
        self.last_output_dir: Path | None = None
        self.resume_requested = False
        self.worker: TranscriptionWorker | None = None
        self.translation_worker: SRTTranslationWorker | None = None
        self.log_dialog = LogViewerDialog(self)

        # Conectar emissor de log ao diálogo
        LogEmitter.register_callback(self.log_dialog.append_log)

        self._init_ui()
        self._detect_system_hardware()

    def _init_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(14)

        # 1. Cabeçalho Principal e Badges de Hardware
        header_layout = QHBoxLayout()

        title_layout = QVBoxLayout()
        lbl_title = QLabel(CONFIG.app_name)
        lbl_title.setObjectName("titleLabel")
        title_layout.addWidget(lbl_title)

        lbl_desc = QLabel("Transcrição precisa por IA (JA, ZH, KO, EN) e streaming para vídeos gigantes de até 1 TB.")
        lbl_desc.setObjectName("subText")
        title_layout.addWidget(lbl_desc)

        header_layout.addLayout(title_layout, stretch=1)
        header_layout.addSpacing(12)

        # Badge de Dispositivo (GPU / CPU)
        self.lbl_hw_badge = QLabel("Detectando hardware...")
        self.lbl_hw_badge.setObjectName("badge")
        header_layout.addWidget(self.lbl_hw_badge, alignment=Qt.AlignVCenter)

        # Botão de Logs
        self.btn_logs = QPushButton("Logs de Execução")
        self.btn_logs.setFixedHeight(32)
        self.btn_logs.clicked.connect(self.log_dialog.show)
        header_layout.addWidget(self.btn_logs, alignment=Qt.AlignVCenter)

        main_layout.addLayout(header_layout)

        # 2. Navegação por Abas (QTabWidget)
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)

        # Aba 1: Transcrição (Fluxo de Trabalho Principal)
        tab_transcription = QWidget()
        self._build_transcription_tab(tab_transcription)
        self.tab_widget.addTab(tab_transcription, "Transcrição")

        # Aba 2: Sobre
        tab_about = QWidget()
        self._build_about_tab(tab_about)
        self.tab_widget.addTab(tab_about, "Sobre")

    def _build_transcription_tab(self, parent_widget: QWidget) -> None:
        """Monta o layout completo da aba de transcrição."""
        layout = QVBoxLayout(parent_widget)
        layout.setContentsMargins(12, 16, 12, 12)
        layout.setSpacing(14)

        # 1. Card de Seleção do Vídeo
        video_card = QFrame()
        video_card.setObjectName("card")
        vcard_layout = QVBoxLayout(video_card)
        vcard_layout.setSpacing(10)

        lbl_video_header = QLabel("ARQUIVO DE VÍDEO:")
        lbl_video_header.setObjectName("sectionHeader")
        vcard_layout.addWidget(lbl_video_header)

        file_row = QHBoxLayout()
        self.txt_video_path = QLineEdit()
        self.txt_video_path.setPlaceholderText("Arraste e solte o arquivo de vídeo aqui ou clique em Selecionar Vídeo...")
        self.txt_video_path.setReadOnly(True)
        file_row.addWidget(self.txt_video_path)

        self.btn_browse = QPushButton("Selecionar Vídeo")
        self.btn_browse.clicked.connect(self._browse_video_file)
        file_row.addWidget(self.btn_browse)

        vcard_layout.addLayout(file_row)

        # Metadados rápidos do arquivo
        self.lbl_media_meta = QLabel("Nenhum arquivo selecionado.")
        self.lbl_media_meta.setObjectName("subText")
        vcard_layout.addWidget(self.lbl_media_meta)

        layout.addWidget(video_card)

        # 2. Card de Configurações (Idioma, Modelo ASR, Faixa de Áudio e Tradução API)
        config_card = QFrame()
        config_card.setObjectName("card")
        config_outer = QVBoxLayout(config_card)
        config_outer.setSpacing(12)

        config_layout = QHBoxLayout()
        config_layout.setSpacing(16)

        # Seletor de Idioma
        lang_group = QVBoxLayout()
        lbl_lang = QLabel("IDIOMA ORIGINAL DO ÁUDIO:")
        lbl_lang.setObjectName("sectionHeader")
        lang_group.addWidget(lbl_lang)

        self.combo_lang = QComboBox()
        self.combo_lang.setMinimumHeight(34)
        for code, name in SUPPORTED_LANGUAGES.items():
            self.combo_lang.addItem(f"{name} ({code.upper()})", userData=code)
        self.combo_lang.currentIndexChanged.connect(self._on_language_changed)
        lang_group.addWidget(self.combo_lang)
        config_layout.addLayout(lang_group, stretch=2)

        # Seletor de Modelo ASR (Kotoba-Whisper v2.0 / Whisper Large-v3 / Turbo)
        model_group = QVBoxLayout()
        lbl_model = QLabel("MODELO ASR (SILERO VAD v6):")
        lbl_model.setObjectName("sectionHeader")
        model_group.addWidget(lbl_model)

        self.combo_model = QComboBox()
        self.combo_model.setMinimumHeight(34)
        self.combo_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for model_id, label in AVAILABLE_ASR_MODELS.items():
            self.combo_model.addItem(label, userData=model_id)
        self.combo_model.setToolTip(
            "Kotoba-Whisper v2.0: especializado em japonês coloquial (padrão para JA).\n"
            "Large-v3-Turbo / Large-v3: recomendados para Chinês, Coreano e Inglês."
        )
        model_group.addWidget(self.combo_model)
        config_layout.addLayout(model_group, stretch=4)

        # Seletor de Faixa de Áudio
        self.track_selector = AudioTrackSelector()
        config_layout.addWidget(self.track_selector, stretch=3)

        config_outer.addLayout(config_layout)

        # Opções limpas do pipeline v2
        options_row = QHBoxLayout()
        options_row.setSpacing(18)

        self.chk_vocal_sep = QCheckBox("Separação vocal IA (Demucs — somente se houver música alta)")
        self.chk_vocal_sep.setChecked(FEATURE_FLAGS.use_vocal_separation)
        self.chk_vocal_sep.setToolTip(
            "Opcional: isola vozes quando há trilha sonora/música muito alta (requer Demucs instalado; mais lento)."
        )
        options_row.addWidget(self.chk_vocal_sep)

        self.chk_translate = QCheckBox("Traduzir para PT-BR via API (Blindada)")
        self.chk_translate.setChecked(FEATURE_FLAGS.enable_api_translation)
        self.chk_translate.setToolTip(
            "Traduz o SRT limpo em lotes JSON validados com bloqueio automático de alucinações."
        )
        self.chk_translate.toggled.connect(self._on_translation_toggled)
        options_row.addWidget(self.chk_translate)
        options_row.addStretch()

        config_outer.addLayout(options_row)

        # Painel de configuração de API (visível apenas quando tradução estiver marcada)
        self.translation_panel = QFrame()
        tr_layout = QHBoxLayout(self.translation_panel)
        tr_layout.setContentsMargins(0, 4, 0, 0)
        tr_layout.setSpacing(12)

        self.combo_tr_provider = QComboBox()
        self.combo_tr_provider.setMinimumHeight(34)
        self.combo_tr_provider.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_tr_provider.setMinimumWidth(260)
        for pid, pinfo in TRANSLATION_PROVIDERS.items():
            self.combo_tr_provider.addItem(pinfo["label"], userData=pid)
        default_prov_idx = self.combo_tr_provider.findData(FEATURE_FLAGS.translation_provider)
        if default_prov_idx >= 0:
            self.combo_tr_provider.setCurrentIndex(default_prov_idx)
        self.combo_tr_provider.currentIndexChanged.connect(self._on_translation_provider_changed)
        tr_layout.addWidget(self.combo_tr_provider, stretch=4)

        self.txt_tr_model = QLineEdit()
        self.txt_tr_model.setMinimumHeight(34)
        self.txt_tr_model.setPlaceholderText("Modelo (ex: gemini-3.5-flash-lite)")
        default_prov = TRANSLATION_PROVIDERS.get(
            FEATURE_FLAGS.translation_provider, TRANSLATION_PROVIDERS["openrouter"]
        )
        self.txt_tr_model.setText(FEATURE_FLAGS.translation_model or default_prov["default_model"])
        tr_layout.addWidget(self.txt_tr_model, stretch=2)

        self.txt_tr_api_key = QLineEdit()
        self.txt_tr_api_key.setMinimumHeight(34)
        self.txt_tr_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_tr_api_key.setPlaceholderText("API Key (ou configure no arquivo .env)")
        self.txt_tr_api_key.setText(FEATURE_FLAGS.translation_api_key)
        self.txt_tr_api_key.textChanged.connect(self._on_api_key_changed)
        tr_layout.addWidget(self.txt_tr_api_key, stretch=3)

        self.translation_panel.setVisible(FEATURE_FLAGS.enable_api_translation)
        config_outer.addWidget(self.translation_panel)

        layout.addWidget(config_card)

        # 3. Card de Progresso em Tempo Real
        self.progress_card = ProgressCard()
        layout.addWidget(self.progress_card)

        # 4. Painel de Controle e Ações
        actions_layout = QHBoxLayout()
        actions_layout.setSpacing(10)

        self.btn_start = QPushButton("Gerar Legenda")
        self.btn_start.setObjectName("primaryBtn")
        self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self._start_transcription)
        actions_layout.addWidget(self.btn_start, stretch=3)

        self.btn_translate_srt = QPushButton("Traduzir SRT Existente")
        self.btn_translate_srt.setFixedHeight(40)
        self.btn_translate_srt.setToolTip(
            "Traduz um arquivo .srt já gerado via API blindada, mantendo o original intacto e salvando <nome>.pt-BR.srt."
        )
        self.btn_translate_srt.clicked.connect(self._translate_existing_srt)
        actions_layout.addWidget(self.btn_translate_srt, stretch=2)

        self.btn_pause = QPushButton("Pausar")
        self.btn_pause.setFixedHeight(40)
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)
        actions_layout.addWidget(self.btn_pause, stretch=1)

        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.setObjectName("dangerBtn")
        self.btn_cancel.setFixedHeight(40)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_transcription)
        actions_layout.addWidget(self.btn_cancel, stretch=1)

        self.btn_open_folder = QPushButton("Abrir Pasta do Vídeo")
        self.btn_open_folder.setFixedHeight(40)
        self.btn_open_folder.setVisible(False)
        self.btn_open_folder.clicked.connect(self._open_output_folder)
        actions_layout.addWidget(self.btn_open_folder, stretch=2)

        layout.addLayout(actions_layout)
        layout.addStretch()

    def _build_about_tab(self, parent_widget: QWidget) -> None:
        """Monta o layout completo da aba Sobre com a logo oficial em moldura de alto contraste."""
        scroll = QScrollArea(parent_widget)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)
        layout.setAlignment(Qt.AlignHCenter | Qt.AlignTop)

        # Card Principal de Apresentação
        about_card = QFrame()
        about_card.setObjectName("cardElevated")
        about_card.setMaximumWidth(740)
        about_card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        card_layout = QVBoxLayout(about_card)
        card_layout.setContentsMargins(24, 18, 24, 18)
        card_layout.setSpacing(10)
        card_layout.setAlignment(Qt.AlignCenter)

        # 1. Moldura do Logo: Fundo branco para garantir 100% de visibilidade da logo preta "CJR DOOM"
        logo_frame = QFrame()
        logo_frame.setObjectName("logoFrame")
        logo_frame.setFixedSize(164, 164)
        logo_frame_layout = QVBoxLayout(logo_frame)
        logo_frame_layout.setContentsMargins(6, 6, 6, 6)
        logo_frame_layout.setAlignment(Qt.AlignCenter)

        lbl_logo = QLabel()
        lbl_logo.setAlignment(Qt.AlignCenter)
        logo_path = CONFIG.get_asset_path("ui/assets/logo.jpg")
        if logo_path.exists():
            pix = QPixmap(str(logo_path))
            if not pix.isNull():
                lbl_logo.setPixmap(pix.scaled(150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            lbl_logo.setText("CJR DOOM")
            lbl_logo.setStyleSheet("color: #000000; font-weight: bold; font-size: 16px;")

        logo_frame_layout.addWidget(lbl_logo)
        card_layout.addWidget(logo_frame, alignment=Qt.AlignCenter)

        # 2. Informações de Versão e Nome Oficial
        lbl_name = QLabel(CONFIG.app_name)
        lbl_name.setStyleSheet("font-size: 20px; font-weight: 600; color: #F0F0F0; margin-top: 6px;")
        lbl_name.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(lbl_name)

        lbl_version = QLabel(f"Version {CONFIG.app_version}")
        lbl_version.setObjectName("subText")
        lbl_version.setStyleSheet("font-family: 'JetBrains Mono', monospace; font-size: 13px; color: #BDBDBD;")
        lbl_version.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(lbl_version)

        # 3. Informações de Autoria
        lbl_dev_title = QLabel("Designed and developed by")
        lbl_dev_title.setStyleSheet("font-size: 14px; color: #BDBDBD; margin-top: 8px;")
        lbl_dev_title.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(lbl_dev_title)

        lbl_author = QLabel("CJRDOOM")
        lbl_author.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {COLOR_ACCENT}; letter-spacing: 1px;")
        lbl_author.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(lbl_author)

        lbl_copyright = QLabel("© 2026 Carlos Junior")
        lbl_copyright.setStyleSheet("font-size: 12px; color: #666666; margin-top: 4px;")
        lbl_copyright.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(lbl_copyright)

        # Linha Divisória
        divider = QFrame()
        divider.setFrameShape(QFrame.HLine)
        divider.setFrameShadow(QFrame.Plain)
        divider.setStyleSheet(f"color: {COLOR_BORDER_SUBTLE}; background-color: {COLOR_BORDER_SUBTLE}; margin-top: 8px; margin-bottom: 8px;")
        card_layout.addWidget(divider)

        # 4. Especificações Técnicas do Sistema
        lbl_specs_title = QLabel("ESPECIFICAÇÕES DO SISTEMA")
        lbl_specs_title.setObjectName("sectionHeader")
        lbl_specs_title.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(lbl_specs_title)

        specs_text = (
            "• Motores ASR: Kotoba-Whisper v2.0 (JA), Whisper Large-v3-Turbo / Large-v3 (CTranslate2)\n"
            "• Detecção de Voz: Silero VAD v6 (ONNX) anti-deriva LSTM 15s/5s + realce de sussurros\n"
            "• Segmentação CJKE: Análise morfológica MeCab (fugashi/unidic-lite) sem cortes em palavras\n"
            "• Tradução Blindada: API Gemini (3.5 Flash-Lite) / OpenRouter / DeepSeek / OpenAI com checkpoint\n"
            "• Aceleração: NVIDIA CUDA (int8_float32 / float16) com Fallback CPU + Demucs opcional\n"
            "• Arquitetura: Streaming em memória RAM (Suporte a vídeos gigantes de até 1 TB)"
        )
        lbl_specs = QLabel(specs_text)
        lbl_specs.setStyleSheet("font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #BDBDBD; line-height: 1.6;")
        card_layout.addWidget(lbl_specs)

        layout.addWidget(about_card)
        scroll.setWidget(container)

        # Definir layout do scroll
        outer_layout = QVBoxLayout(parent_widget)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(scroll)

    def _detect_system_hardware(self) -> None:
        """Detecta GPU/CPU em segundo plano para não travar a inicialização da janela."""
        def on_detect():
            hw = HardwareDetector.detect()
            if hw.cuda_available:
                self.lbl_hw_badge.setText(f"GPU: {hw.device_name} ({hw.recommended_compute_type.upper()})")
                self.lbl_hw_badge.setObjectName("badgeGpu")
            else:
                self.lbl_hw_badge.setText(f"CPU: {hw.device_name} ({hw.cpu_threads}T)")
                self.lbl_hw_badge.setObjectName("badge")
            # Forçar atualização de estilo
            self.lbl_hw_badge.style().unpolish(self.lbl_hw_badge)
            self.lbl_hw_badge.style().polish(self.lbl_hw_badge)

        QTimer.singleShot(50, on_detect)

    def _browse_video_file(self) -> None:
        """Abre o diálogo nativo do sistema para escolha do arquivo de vídeo."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar Arquivo de Vídeo",
            "",
            "Arquivos de Vídeo (*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.webm *.m4v);;Todos os Arquivos (*.*)"
        )
        if file_path:
            self._load_video_file(file_path)

    def _load_video_file(self, file_path_str: str) -> None:
        """Analisa a mídia selecionada via FFprobe e preenche a UI."""
        path = Path(file_path_str).resolve()
        if not path.is_file():
            QMessageBox.warning(self, "Arquivo Inválido", "O caminho selecionado não corresponde a um arquivo válido.")
            return

        self.txt_video_path.setText(str(path))
        self.progress_card.reset()
        self.btn_start.setEnabled(False)
        self.lbl_media_meta.setText("Inspecionando faixas e metadados via FFprobe...")

        try:
            media_info = MediaAnalyzer.analyze(path)
            self.current_media_info = media_info

            # Atualizar metadados rápidos
            tracks_count = len(media_info.audio_tracks)
            meta_str = (
                f"Formato: {media_info.format_name.upper()}  •  "
                f"Tamanho: {media_info.formatted_size}  •  "
                f"Duração: {media_info.formatted_duration}  •  "
                f"Faixas de áudio: {tracks_count}"
            )
            self.lbl_media_meta.setText(meta_str)

            # Atualizar seletor de faixas
            selected_lang = self.combo_lang.currentData() or "en"
            self.track_selector.set_tracks(media_info.audio_tracks, selected_lang)

            # Verificar checkpoints existentes para este arquivo
            fingerprint = VideoFingerprint.calculate(path, media_info.duration_sec)
            self.current_fingerprint = fingerprint

            chk_mgr = CheckpointManager()
            if chk_mgr.has_active_checkpoint(fingerprint):
                meta = chk_mgr.get_checkpoint_metadata(fingerprint)
                processed = meta.get("processed_duration_sec", 0.0) if meta else 0.0
                reply = QMessageBox.question(
                    self,
                    "Continuar Transcrição Anterior?",
                    f"Foi detectada uma sessão anterior interrompida para este vídeo ({processed:.1f}s concluídos).\n\n"
                    f"Deseja retomar de onde parou?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes
                )
                self.resume_requested = (reply == QMessageBox.StandardButton.Yes)
                if self.resume_requested:
                    self.progress_card.set_stage(f"Checkpoint encontrado. Pronto para continuar a partir de {processed:.1f}s.")
            else:
                self.resume_requested = False

            self.btn_start.setEnabled(True)
            self.btn_open_folder.setVisible(False)
            if not self.resume_requested:
                self.progress_card.set_stage("Pronto para gerar legenda.")

        except Exception as e:
            QMessageBox.critical(self, "Erro ao Analisar Vídeo", str(e))
            self.lbl_media_meta.setText("Erro ao inspecionar arquivo.")
            self.btn_start.setEnabled(False)

    def _on_language_changed(self) -> None:
        """Ao mudar o idioma, seleciona o modelo ASR ideal e re-analisa as faixas de áudio."""
        selected_lang = self.combo_lang.currentData() or "en"
        if hasattr(self, "combo_model"):
            rec_model = DEFAULT_MODEL_BY_LANG.get(selected_lang, "large-v3-turbo")
            idx = self.combo_model.findData(rec_model)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)
        if self.current_media_info and self.current_media_info.audio_tracks:
            self.track_selector.set_tracks(self.current_media_info.audio_tracks, selected_lang)

    def _on_translation_toggled(self, checked: bool) -> None:
        if hasattr(self, "translation_panel"):
            self.translation_panel.setVisible(checked)

    def _on_translation_provider_changed(self) -> None:
        pid = self.combo_tr_provider.currentData()
        info = TRANSLATION_PROVIDERS.get(pid)
        if info and hasattr(self, "txt_tr_model"):
            self.txt_tr_model.setText(info["default_model"])

    def _on_api_key_changed(self, text: str) -> None:
        """Seleciona automaticamente Google Gemini API (AI Studio) ao colar chave 'AQ.' ou 'AIza'."""
        key = text.strip()
        if not hasattr(self, "combo_tr_provider"):
            return
        if key.startswith("AQ.") or key.startswith("AIza"):
            cur = self.combo_tr_provider.currentData()
            if cur not in ("gemini", "vertex_ai"):
                idx = self.combo_tr_provider.findData("gemini")
                if idx >= 0:
                    self.combo_tr_provider.setCurrentIndex(idx)

    def _start_transcription(self) -> None:
        """Inicia a execução do worker assíncrono v2."""
        if not self.current_media_info:
            return

        lang_code = self.combo_lang.currentData()
        track_index = self.track_selector.get_selected_track_index()
        selected_model = (
            self.combo_model.currentData()
            if hasattr(self, "combo_model")
            else DEFAULT_MODEL_BY_LANG.get(lang_code, "large-v3-turbo")
        )

        # Aplicar configurações selecionadas na UI
        if hasattr(self, "chk_vocal_sep"):
            FEATURE_FLAGS.use_vocal_separation = self.chk_vocal_sep.isChecked()

        # Montar configuração de tradução API (somente se marcada)
        translation_cfg: TranslationConfig | None = None
        if hasattr(self, "chk_translate") and self.chk_translate.isChecked():
            api_key = self.txt_tr_api_key.text().strip()
            if not api_key:
                QMessageBox.warning(
                    self,
                    "Chave de API Necessária",
                    "Você ativou a tradução via API, mas o campo API Key está vazio.\n\n"
                    "Informe sua chave (OpenRouter, DeepSeek, Gemini ou OpenAI) ou desmarque a opção "
                    "para gerar apenas o arquivo SRT no idioma original.",
                )
                return
            translation_cfg = TranslationConfig(
                provider=self.combo_tr_provider.currentData() or "gemini",
                api_key=api_key,
                base_url=FEATURE_FLAGS.translation_api_base_url,
                model=self.txt_tr_model.text().strip(),
                source_lang=lang_code,
                target_lang=FEATURE_FLAGS.translation_target_lang,
                batch_size=FEATURE_FLAGS.translation_batch_size,
                inter_batch_delay_sec=FEATURE_FLAGS.translation_inter_batch_delay_sec,
            )

        self._set_ui_processing_state(is_processing=True)
        self.btn_open_folder.setVisible(False)

        # Criar e iniciar worker v2
        self.worker = TranscriptionWorker(
            video_path=self.current_media_info.file_path,
            language_code=lang_code,
            audio_track_index=track_index,
            model_name=selected_model,
            resume_from_checkpoint=self.resume_requested,
            translation_config=translation_cfg,
            parent=self,
        )

        self.worker.stage_changed.connect(self.progress_card.set_stage)
        self.worker.progress_updated.connect(self.progress_card.update_progress)
        self.worker.paused_status.connect(self._on_worker_paused_status)
        self.worker.cancelled.connect(self._on_transcription_cancelled)
        self.worker.finished.connect(self._on_transcription_finished)
        self.worker.error_occurred.connect(self._on_transcription_error)

        self.worker.start()

    def _translate_existing_srt(self) -> None:
        """Abre um arquivo .srt já gerado e traduz via API blindada preservando o original intacto."""
        # Exibir painel da API caso ainda esteja recolhido
        if hasattr(self, "chk_translate") and not self.chk_translate.isChecked():
            self.chk_translate.setChecked(True)

        api_key = self.txt_tr_api_key.text().strip() if hasattr(self, "txt_tr_api_key") else ""
        if not api_key:
            QMessageBox.information(
                self,
                "Configurar Chave da API",
                "Selecione o provedor (ex.: Google Gemini API) e informe sua API Key acima "
                "(ou configure no arquivo .env), depois clique novamente em 'Traduzir SRT Existente'.",
            )
            if hasattr(self, "txt_tr_api_key"):
                self.txt_tr_api_key.setFocus()
            return

        start_dir = ""
        if self.current_media_info:
            start_dir = str(self.current_media_info.file_path.parent)
        elif self.last_output_dir:
            start_dir = str(self.last_output_dir)

        srt_file, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar Legenda SRT para Traduzir",
            start_dir,
            "Legendas SRT (*.srt);;Todos os Arquivos (*.*)",
        )
        if not srt_file:
            return

        lang_code = self.combo_lang.currentData() or "ja"
        translation_cfg = TranslationConfig(
            provider=self.combo_tr_provider.currentData() or "gemini",
            api_key=api_key,
            base_url=FEATURE_FLAGS.translation_api_base_url,
            model=self.txt_tr_model.text().strip(),
            source_lang=lang_code,
            target_lang=FEATURE_FLAGS.translation_target_lang,
            batch_size=FEATURE_FLAGS.translation_batch_size,
            inter_batch_delay_sec=FEATURE_FLAGS.translation_inter_batch_delay_sec,
        )

        self.progress_card.reset()
        self._set_ui_processing_state(is_processing=True, allow_pause=False)
        self.btn_open_folder.setVisible(False)
        self.last_output_dir = Path(srt_file).resolve().parent

        self.translation_worker = SRTTranslationWorker(
            srt_path=srt_file,
            translation_config=translation_cfg,
            parent=self,
        )
        self.translation_worker.stage_changed.connect(self.progress_card.set_stage)
        self.translation_worker.progress_updated.connect(self.progress_card.update_progress)
        self.translation_worker.cancelled.connect(self._on_srt_translation_cancelled)
        self.translation_worker.finished.connect(self._on_srt_translation_finished)
        self.translation_worker.error_occurred.connect(self._on_transcription_error)
        self.translation_worker.start()

    def _on_srt_translation_cancelled(self) -> None:
        self._set_ui_processing_state(is_processing=False)
        self.progress_card.set_stage("Tradução cancelada. O arquivo SRT original permanece intacto.")

    def _on_srt_translation_finished(self, results: dict) -> None:
        self._set_ui_processing_state(is_processing=False)
        self.btn_open_folder.setVisible(True)

        orig_path = Path(results.get("original_srt_path", ""))
        tr_path = Path(results.get("translated_srt_path", ""))
        self.last_output_dir = tr_path.parent
        count = results.get("subtitles_count", 0)
        elapsed = results.get("elapsed_sec", 0.0)
        stats = results.get("translation_stats") or {}

        msg = (
            f"Tradução concluída com sucesso!\n\n"
            f"• Original preservado: {orig_path.name}\n"
            f"• Legenda traduzida: {tr_path.name}\n"
            f"• Total de blocos: {count} (retries cirúrgicos: {stats.get('retried', 0)}, fallbacks: {stats.get('fallbacks', 0)})\n"
            f"• Tempo: {elapsed:.1f}s\n"
            f"• Pasta: {tr_path.parent}"
        )
        QMessageBox.information(self, "Tradução Concluída", msg)

    def _toggle_pause(self) -> None:
        if not self.worker:
            return
        if self.btn_pause.text() == "Pausar":
            self.worker.pause()
            self.btn_pause.setText("Continuar")
        else:
            self.worker.resume_job()
            self.btn_pause.setText("Pausar")

    def _on_worker_paused_status(self, is_paused: bool) -> None:
        if is_paused:
            self.btn_pause.setText("Continuar")
        else:
            self.btn_pause.setText("Pausar")

    def _cancel_transcription(self) -> None:
        if self.translation_worker and self.translation_worker.isRunning():
            self.progress_card.set_stage("Cancelando tradução...")
            self.btn_cancel.setEnabled(False)
            self.translation_worker.cancel()
            return

        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Confirmar Cancelamento",
                "Deseja realmente cancelar a transcrição?\nO progresso salvo até o último bloco será preservado.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.progress_card.set_stage("Cancelando de forma segura...")
                self.btn_cancel.setEnabled(False)
                self.worker.cancel()

    def _on_transcription_cancelled(self) -> None:
        self._set_ui_processing_state(is_processing=False)
        self.progress_card.set_stage("Transcrição cancelada. Progresso salvo no checkpoint.")
        QMessageBox.information(
            self,
            "Cancelado",
            "O processamento foi interrompido.\nVocê poderá continuar mais tarde de onde parou."
        )

    def _on_transcription_finished(self, results: dict) -> None:
        self._set_ui_processing_state(is_processing=False)
        self.btn_open_folder.setVisible(True)

        srt_path = results.get("srt_path", "")
        translated_srt = results.get("translated_srt_path")
        count = results.get("subtitles_count", 0)
        elapsed = results.get("elapsed_sec", 0.0)
        dur = results.get("duration_sec", 0.0)
        model_used = results.get("model_name", "").split("/")[-1]

        mins = int(elapsed // 60)
        secs = int(elapsed % 60)

        extra_tr = f"\n• Legenda traduzida (PT-BR): {Path(translated_srt).name}" if translated_srt else ""
        msg = (
            f"Legenda gerada com sucesso!\n\n"
            f"• Arquivo original: {Path(srt_path).name}{extra_tr}\n"
            f"• Modelo ASR: {model_used}\n"
            f"• Total de legendas: {count}\n"
            f"• Duração do vídeo: {ProgressCard._format_sec(dur)}\n"
            f"• Tempo de processamento: {mins}m {secs}s\n"
            f"• Salvo em: {srt_path}"
        )
        QMessageBox.information(self, "Processamento Concluído", msg)

    def _on_transcription_error(self, title: str, details: str) -> None:
        self._set_ui_processing_state(is_processing=False)
        self.progress_card.set_stage("Falha no processamento.")

        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Icon.Critical)
        msg_box.setWindowTitle("Erro na Transcrição")
        msg_box.setText(title)
        if details:
            msg_box.setDetailedText(details)
        msg_box.exec()

    def _open_output_folder(self) -> None:
        target_dir = None
        if self.last_output_dir and self.last_output_dir.exists():
            target_dir = self.last_output_dir
        elif self.current_media_info:
            target_dir = self.current_media_info.file_path.parent

        if target_dir:
            folder = str(target_dir)
            if sys.platform == "win32":
                os.startfile(folder)
            elif sys.platform == "darwin":
                subprocess.run(["open", folder])
            else:
                subprocess.run(["xdg-open", folder])

    def _set_ui_processing_state(self, is_processing: bool, allow_pause: bool = True) -> None:
        self.btn_start.setEnabled((not is_processing) and (self.current_media_info is not None))
        if hasattr(self, "btn_translate_srt"):
            self.btn_translate_srt.setEnabled(not is_processing)
        self.btn_browse.setEnabled(not is_processing)
        self.combo_lang.setEnabled(not is_processing)
        if hasattr(self, "combo_model"):
            self.combo_model.setEnabled(not is_processing)
        if hasattr(self, "chk_vocal_sep"):
            self.chk_vocal_sep.setEnabled(not is_processing)
        if hasattr(self, "chk_translate"):
            self.chk_translate.setEnabled(not is_processing)
        if hasattr(self, "translation_panel"):
            self.translation_panel.setEnabled(not is_processing)
        self.track_selector.setEnabled(not is_processing)

        self.btn_pause.setEnabled(is_processing and allow_pause)
        self.btn_pause.setText("Pausar")
        self.btn_cancel.setEnabled(is_processing)

    # Suporte a Drag & Drop
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            local_path = urls[0].toLocalFile()
            if local_path:
                self._load_video_file(local_path)

    def closeEvent(self, event) -> None:
        """Garante encerramento limpo das threads ao fechar a janela."""
        active_worker = None
        if self.worker and self.worker.isRunning():
            active_worker = self.worker
        elif self.translation_worker and self.translation_worker.isRunning():
            active_worker = self.translation_worker

        if active_worker is not None:
            reply = QMessageBox.question(
                self,
                "Sair do Aplicativo",
                "Um processamento está em andamento. Deseja cancelar e sair?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                active_worker.cancel()
                active_worker.wait(3000)
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()
