"""
Detector especializado de alucinações (hallucinations), repetições cíclicas e ruídos para Whisper.
"""

from typing import Sequence
import logging
import re
from difflib import SequenceMatcher

from subtitles.models import TranscriptionSegment

logger = logging.getLogger(__name__)

# Frases clássicas de alucinação do Whisper por idioma geradas em silêncio, música ou ruídos
KNOWN_HALLUCINATIONS_BY_LANG: dict[str, list[str]] = {
    "ja": [
        "ご視聴ありがとうございました",
        "ご視聴いただきありがとうございました",
        "チャンネル登録よろしくお願いします",
        "高評価チャンネル登録",
        "チャンネル登録",
        "ご清聴ありがとうございました",
        "最後までご視聴いただき",
        "次の動画でお会いしましょう",
        "お疲れ様でした",
        "ありがとうございました",  # se isolado em silêncio de 5s
        "字幕：",
        "翻訳：",
    ],
    "en": [
        "Subtitles by",
        "Thank you for watching",
        "Please subscribe",
        "Thanks for watching",
        "Like and subscribe",
        "See you in the next video",
        "Transcribed by",
        "Translated by",
    ],
    "zh": [
        "谢谢观看",
        "感謝觀看",
        "请订阅",
        "歡迎訂閱",
        "点赞和订阅",
        "字幕由",
        "下期视频再见",
        "感谢大家的收看",
        "不吝赐教",
    ],
    "ko": [
        "시청해 주셔서 감사합니다",
        "구독과 좋아요",
        "구독 부탁드립니다",
        "다음 영상에서 만나요",
        "자막 제작",
    ],
}

# Compatibilidade retroativa
KNOWN_JA_HALLUCINATIONS = KNOWN_HALLUCINATIONS_BY_LANG["ja"]

# Padrões de descrição de áudio/música
NON_SPEECH_TAG_PATTERNS = [
    r"^[\[\(（【](?:音楽|拍手|歓声|笑い|沈黙|ため息|喘ぎ声|ノイズ|BGM|Music|Applause|Laughter)[\]\)）】]$",
    r"^[♪♫♩♬\s\.\,\-]+$",
]


class HallucinationDetector:
    """
    Detecta anomalias geradas pelo Whisper quando o modelo tenta interpretar silêncios,
    músicas de fundo ou entra em loops de auto-atenção cíclicos.
    """

    @classmethod
    def is_hallucination(cls, segment: TranscriptionSegment, language: str = "ja") -> bool:
        """Retorna True se o segmento for uma alucinação com alta probabilidade."""
        text = segment.text.strip()
        if not text:
            return True

        # 1. Tags de som/música puras (ex: [音楽], (拍手))
        for pat in NON_SPEECH_TAG_PATTERNS:
            if re.match(pat, text, re.IGNORECASE):
                logger.debug(f"Descartando tag de não-fala: '{text}' em [{segment.start:.1f}s - {segment.end:.1f}s]")
                return True

        # 2. Frases clássicas de créditos/YouTube geradas em silêncio por idioma
        target_phrases = list(KNOWN_HALLUCINATIONS_BY_LANG.get(language, []))
        if language != "en":
            target_phrases.extend(KNOWN_HALLUCINATIONS_BY_LANG.get("en", []))

        for h in target_phrases:
            if h.lower() in text.lower():
                # Se no_speech_prob for moderado/alto ou logprob baixo, é 100% alucinação
                if segment.no_speech_prob > 0.25 or segment.avg_logprob < -0.40 or (segment.end - segment.start) < 2.0:
                    logger.warning(f"Alucinação padrão de silêncio detectada e descartada ({language}): '{text}'")
                    return True

        # 3. Integração com RepetitionDetector (loops tipo ららら, うぅぅ, あ〜〜)
        from transcription.repetition_detector import RepetitionDetector
        is_rep, rep_reason = RepetitionDetector.is_extreme_repetition(text)
        if is_rep:
            logger.warning(f"Alucinação de repetição extrema detectada e descartada: '{text}' ({rep_reason})")
            return True

        # 4. Gagueira ou repetição de caractere único (ex: "ああああああ", "ね、ね、ね、ね、ね")
        clean_text = re.sub(r"[\s\.,、。!?！？…\-]+", "", text)
        if len(clean_text) >= 6:
            for char in set(clean_text):
                if clean_text.count(char) / len(clean_text) >= 0.75:
                    logger.warning(f"Alucinação de caractere repetitivo detectada: '{text}'")
                    return True

        # 5. Repetição cíclica de palavras ou frases curtas (preservando repetições enfáticas JAV válidas)
        from core.config import FEATURE_FLAGS
        from japanese.jav_profile import is_legitimate_emphatic_repetition, is_distant_background_announcement

        if not (language == "ja" and getattr(FEATURE_FLAGS, "is_jav_profile", False) and is_legitimate_emphatic_repetition(text)):
            if cls._has_cyclic_repetition(text):
                logger.warning(f"Alucinação de loop cíclico detectada: '{text}'")
                return True

        # 5b. Fala secundária distante: anúncios formais gravados de transporte público (trem/metrô/ônibus)
        # Apenas descarta quando há sinal acústico/estatístico de segundo plano (distante/baixo SNR)
        if (
            language == "ja"
            and getattr(FEATURE_FLAGS, "filter_background_announcements", False)
            and is_distant_background_announcement(text)
        ):
            is_distant_bg = (
                segment.no_speech_prob > 0.28
                or segment.avg_logprob < -0.55
                or (0.0 < segment.acoustic_score < 0.012)
            )
            if is_distant_bg:
                logger.info(f"Anúncio formal distante de transporte/fundo filtrado: '{text}'")
                return True

        # 6. Segmento com no_speech_prob extremamente alto (> 0.85) e texto genérico curto
        if segment.no_speech_prob > 0.85 and len(clean_text) <= 5:
            logger.warning(f"Segmento em silêncio descartado (no_speech={segment.no_speech_prob:.2f}): '{text}'")
            return True

        return False

    @classmethod
    def filter_hallucinations(
        cls,
        segments: Sequence[TranscriptionSegment],
        language: str = "ja"
    ) -> list[TranscriptionSegment]:
        """Filtra e descarta segmentos que são comprovadamente alucinações."""
        return [s for s in segments if not cls.is_hallucination(s, language=language)]

    @staticmethod
    def _has_cyclic_repetition(text: str) -> bool:
        """Detecta se uma frase tem repetições cíclicas de blocos de texto."""
        words = text.split()
        if len(words) >= 6:
            half = len(words) // 2
            first_half = " ".join(words[:half])
            second_half = " ".join(words[half:half*2])
            if SequenceMatcher(None, first_half, second_half).ratio() > 0.88:
                return True

        # Para japonês sem espaços (busca por n-gramas repetidos 3+ vezes)
        clean = re.sub(r"\s+", "", text)
        if len(clean) >= 12:
            for n in [3, 4, 5, 6]:
                for i in range(len(clean) - n * 3 + 1):
                    pat = clean[i:i+n]
                    if clean.count(pat) >= 3 and (len(pat) * clean.count(pat)) / len(clean) >= 0.70:
                        return True

        return False
