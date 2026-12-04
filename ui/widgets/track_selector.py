"""
Widget customizado para seleção de faixa de áudio de arquivos de vídeo multi-track.
"""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QComboBox
from media.probe import AudioTrackInfo


# Mapeamento de códigos de 2 letras para códigos ISO-639-2 (3 letras) e nomes comuns
LANGUAGE_CODE_ALIASES: dict[str, set[str]] = {
    "ja": {"ja", "jpn", "japanese", "jap", "jp"},
    "zh": {"zh", "chi", "zho", "chinese", "mandarin", "cantonese", "cmn", "yue"},
    "ko": {"ko", "kor", "korean"},
    "en": {"en", "eng", "english"},
}


class AudioTrackSelector(QWidget):
    """Componente que apresenta e permite ao usuário selecionar faixas de áudio."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.label = QLabel("FAIXA DE ÁUDIO:")
        self.label.setObjectName("sectionHeader")
        layout.addWidget(self.label)

        self.combo = QComboBox()
        self.combo.setMinimumHeight(34)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        layout.addWidget(self.combo)

        self._tracks: list[AudioTrackInfo] = []

    def set_tracks(self, tracks: list[AudioTrackInfo], selected_lang_code: str = "") -> None:
        """Popula o combobox com as faixas disponíveis e seleciona a mais provável."""
        self._tracks = tracks
        self.combo.clear()

        if not tracks:
            self.combo.addItem("Nenhuma faixa de áudio encontrada")
            self.combo.setEnabled(False)
            return

        self.combo.setEnabled(True)
        best_index = 0
        target_aliases = (
            LANGUAGE_CODE_ALIASES.get(selected_lang_code.lower(), {selected_lang_code.lower()})
            if selected_lang_code else set()
        )

        for i, track in enumerate(tracks):
            self.combo.addItem(track.display_name, userData=track.audio_index)

            # Auto-seleção inteligente: se o idioma ou título da faixa coincidir com o idioma escolhido
            track_lang = (track.language or "").lower()
            track_title = (track.title or "").lower()

            matches_lang = any(
                alias == track_lang or alias in track_lang or alias in track_title
                for alias in target_aliases
            )

            if matches_lang:
                best_index = i
            elif track.is_default and best_index == 0:
                best_index = i

        self.combo.setCurrentIndex(best_index)

    def get_selected_track_index(self) -> int:
        """Retorna o audio_index selecionado para passar ao FFmpeg."""
        data = self.combo.currentData()
        if data is not None:
            return int(data)
        return 0
