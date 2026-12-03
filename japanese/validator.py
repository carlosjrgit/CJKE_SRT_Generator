"""
Validador linguístico especializado para transcrições em língua japonesa.
Diferencia erros reais de ASR de características legítimas do japonês falado (Kansai-ben, gírias, elipses).
"""

from typing import Sequence
import logging
import re

from core.config import FEATURE_FLAGS
from subtitles.models import TranscriptionSegment, ConfidenceLevel
from japanese.morphology import JapaneseMorphologyAnalyzer, MorphemeToken, KANSAI_MARKERS
from japanese.jav_profile import (
    ALL_JAV_LEXICAL_TERMS,
    JAV_PHONETIC_CONTRACTIONS,
    contains_real_lexical_content,
    detect_jav_homophone_anomalies,
)

logger = logging.getLogger(__name__)

# Combinações válidas de partículas compostas em japonês
VALID_COMPOUND_PARTICLES = {
    "には", "では", "とは", "からは", "までは", "へは", "よりは",
    "にも", "でも", "とも", "からも", "までも", "へも", "よりも",
    "ので", "のに", "ても", "ても", "でも", "って", "やら", "だの", "とか",
    "かね", "かな", "かしら", "わね", "わよ", "だよ", "だね", "やね", "やな"
}

# Onomatopeias comuns do japonês
COMMON_ONOMATOPOEIA = {
    "ドキドキ", "ワクワク", "ペコペコ", "ギリギリ", "イライラ", "ニコニコ",
    "キラキラ", "ピカピカ", "バラバラ", "ゴロゴロ", "サラサラ", "ツルツル",
    "フワフワ", "モグモグ", "バタバタ", "ガタガタ", "ゾクゾク", "ワイワイ"
}

# Contrações coloquiais legítimas (incluindo contrações fonéticas da fala rápida/intensa)
VALID_CONTRACTIONS = {
    "てる", "てた", "てく", "てった", "とく", "といた", "なきゃ", "なくちゃ",
    "ちゃう", "ちゃった", "じゃう", "じゃった", "っけ", "じゃん", "だろ", "でしょ",
} | JAV_PHONETIC_CONTRACTIONS


class JapaneseTranscriptValidator:
    """
    Analisa a consistência sintática e semântica de frases em japonês,
    identificando segmentos corrompidos sem penalizar linguagem casual ou dialetos.
    """

    @classmethod
    def validate_segment(cls, segment: TranscriptionSegment) -> TranscriptionSegment:
        """
        Executa a validação morfológica e anota anomalias linguísticas no segmento.
        """
        text = segment.text.strip()
        if not text:
            return segment

        tokens = JapaneseMorphologyAnalyzer.analyze(text)
        segment.morphology_tokens = [t.to_dict() for t in tokens]

        anomalies: list[str] = []

        # 1. Checar anomalias de partículas consecutivas inválidas (ex: をを, がに, にを)
        particle_anomaly = cls._check_particle_anomalies(tokens)
        if particle_anomaly:
            anomalies.append(particle_anomaly)

        # 2. Checar kanji isolado sem leitura ou ruído sem sentido
        if cls._has_unnatural_kanji_clusters(text):
            anomalies.append("Sequência atípica de kanji desconexos sem partículas")

        # 3. Checar início inválido de frase com sokuon isolado ("っ" inicial solto)
        # Na fala ofegante/entrecortada por respiração (ex: "っ、ダメ…", "っ…まって"), só sinalizar
        # se não houver palavra léxica real após o sokuon inicial.
        if text.startswith("っ") or text.startswith("ッ"):
            remainder = text.lstrip("っッ、。…・, ")
            if len(text) <= 3 or (
                not any(k in text for k in ["って", "っけ", "っち"])
                and not contains_real_lexical_content(remainder)
            ):
                anomalies.append("Início anômalo com sokuon isolado")

        # 4. Avaliar se o segmento é composto exclusivamente por partículas soltas
        if len(tokens) >= 2 and all(t.is_particle for t in tokens):
            anomalies.append("Segmento composto exclusivamente por partículas desconexas")

        # 5. No perfil JAV, sinalizar possíveis erros de homófono do Whisper para revisão contextual
        if getattr(FEATURE_FLAGS, "is_jav_profile", False):
            homophone_warnings = detect_jav_homophone_anomalies(text)
            if homophone_warnings:
                anomalies.extend(homophone_warnings)

        # Atualizar suspeita e razões
        if anomalies:
            segment.suspicion_reasons.extend(anomalies)
            segment.is_suspicious = True
            # Rebaixar nível de confiança se havia suspeita linguística grave
            if segment.confidence_level == ConfidenceLevel.HIGH:
                segment.confidence_level = ConfidenceLevel.MEDIUM
            logger.debug(f"[VALIDADOR JA] Anomalias detectadas no segmento #{segment.id}: {', '.join(anomalies)} ('{text}')")

        return segment

    @classmethod
    def validate_all(cls, segments: Sequence[TranscriptionSegment]) -> list[TranscriptionSegment]:
        """Aplica validação morfológica a todos os segmentos."""
        return [cls.validate_segment(s) for s in segments]

    @classmethod
    def is_natural_casual_or_dialect(cls, text: str) -> bool:
        """
        Verifica se um texto que poderia parecer incomum para gramática formal
        é na verdade uma expressão válida de Kansai-ben, gíria ou onomatopeia.
        """
        clean = text.strip()
        if any(marker in clean for marker in KANSAI_MARKERS):
            return True
        if any(ono in clean for ono in COMMON_ONOMATOPOEIA):
            return True
        if any(c in clean for c in VALID_CONTRACTIONS):
            return True
        if any(term in clean for term in ALL_JAV_LEXICAL_TERMS):
            return True
        return False

    @staticmethod
    def _check_particle_anomalies(tokens: list[MorphemeToken]) -> str | None:
        """Identifica combinações sintaticamente ilegais de partículas adjacentes."""
        for i in range(len(tokens) - 1):
            t1 = tokens[i]
            t2 = tokens[i + 1]

            if t1.is_particle and t2.is_particle:
                combo = t1.surface + t2.surface
                # Se for a mesma partícula repetida (ex: をを, がが, にに)
                if t1.surface == t2.surface and t1.surface in ("を", "が", "に", "へ", "で", "と", "は"):
                    return f"Partícula repetida ilegalmente ({combo})"

                # Combinações ilícitas de caso direto
                if t1.surface in ("を", "が") and t2.surface in ("を", "が", "に", "で", "へ"):
                    if combo not in VALID_COMPOUND_PARTICLES:
                        return f"Combinação de partículas gramaticalmente inválida ({combo})"

        return None

    @staticmethod
    def _has_unnatural_kanji_clusters(text: str) -> bool:
        """Identifica aglomerados longos de kanji (> 10 kanjis seguidos sem partículas) que são raros na fala."""
        kanji_clusters = re.findall(r"[一-龯]{12,}", text)
        return len(kanji_clusters) > 0
