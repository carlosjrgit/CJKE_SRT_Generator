import logging
from core.config import FEATURE_FLAGS
from subtitles.models import TranscriptionSegment, RejectionReason

logger = logging.getLogger(__name__)

# Respostas conversacionais ultracurtas legítimas em japonês (aizuchi, interjeições, confirmações e expressões frequentes)
LEGITIMATE_SHORT_JA_UTTERANCES = {
    "うん", "え", "え？", "はい", "何", "何？", "なに", "なに？", "そう",
    "マジ", "マジ？", "ほんま", "ほんま？", "ええ", "いや", "おん", "あ",
    "ああ", "ううん", "そうだね", "そっか", "わかった", "はい！", "えっ", "うん！",
    "だめ", "ダメ", "すごい", "スゴイ", "やばい", "ヤバい", "まって", "待って",
    "やだ", "イヤ", "いく", "イク", "あっ", "んっ", "はぁ", "ふぅ", "いい", "イイ", "もっと"
}



class MicroSegmentValidator:
    """
    Verifica a plausibilidade física da relação entre a duração temporal do áudio
    e a quantidade de texto gerado pelo ASR, sem descartar falas ultracurtas legítimas do japonês.
    """

    @classmethod
    def validate(cls, segment: TranscriptionSegment, language: str = "ja") -> tuple[bool, str | None]:
        """
        Retorna (is_valid, rejection_reason). Se inválido, indica o motivo do descarte.
        """
        duration = segment.duration
        clean_text = segment.final_text.strip()

        if not clean_text:
            return False, RejectionReason.NON_SPEECH

        # 1. Duração microscópica quase nula (< 40ms)
        if duration <= 0.04:
            return False, RejectionReason.MICRO_SEGMENT

        # 2. Exceção para falas conversacionais ultracurtas legítimas japonesas (ex: うん, はい, え？, マジ？)
        stripped_punct = clean_text.rstrip("?？！!。、…")
        is_legit_short = (clean_text in LEGITIMATE_SHORT_JA_UTTERANCES or stripped_punct in LEGITIMATE_SHORT_JA_UTTERANCES)
        if is_legit_short and language == "ja":
            # Se a confiança for instável / crítica (< 0.50) ou tiver evidência de silêncio (no_speech > 0.45 e logprob ruim), rejeita
            if segment.confidence_score < 0.50 or (segment.no_speech_prob > 0.45 and segment.avg_logprob < -0.90):
                return False, RejectionReason.MICRO_SEGMENT
            return True, None

        # 3. Taxa de caracteres por segundo fisicamente impossível (ex: 20 caracteres em 0.2s)
        chars_per_sec = len(clean_text) / duration
        if chars_per_sec > FEATURE_FLAGS.max_chars_per_sec and duration < 0.80:
            logger.warning(
                f"[GUARD REJEIÇÃO] Taxa de texto impossível detectada: {len(clean_text)} chars em {duration:.2f}s "
                f"({chars_per_sec:.1f} chars/s > limite {FEATURE_FLAGS.max_chars_per_sec}): '{clean_text}'"
            )
            return False, RejectionReason.IMPOSSIBLE_TEXT_RATE

        # 4. Microsegmentos (< 350ms) com baixa confiança acústica e texto longo
        if duration < FEATURE_FLAGS.min_valid_segment_duration:
            if (segment.confidence_score < 0.45 and segment.no_speech_prob > 0.45) or len(clean_text) > 8:
                logger.warning(
                    f"[GUARD REJEIÇÃO] Microsegmento instável descartado ({duration:.2f}s, Confiança: {segment.confidence_score:.2f}): '{clean_text}'"
                )
                return False, RejectionReason.MICRO_SEGMENT

        # 5. Alta taxa de compressão associada a baixa confiança (apenas para textos longos de alucinação cíclica)
        if len(clean_text) > 15 and segment.compression_ratio > 2.6 and segment.confidence_score < 0.65:
            logger.warning(
                f"[GUARD REJEIÇÃO] Segmento longo com taxa de compressão anômala ({segment.compression_ratio:.2f}): '{clean_text}'"
            )
            return False, RejectionReason.HIGH_COMPRESSION_RATIO

        return True, None
