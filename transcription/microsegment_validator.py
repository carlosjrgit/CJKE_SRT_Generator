import logging
import re

from core.config import FEATURE_FLAGS
from subtitles.models import TranscriptionSegment, RejectionReason
from japanese.jav_profile import ALL_JAV_LEXICAL_TERMS, EMPHATIC_REPEATABLE_JA_TERMS

logger = logging.getLogger(__name__)

# Interjeições/suspiros mínimos altamente suscetíveis a falso positivo em respirações/gemidos
# com VAD sensível a sussurros (exigem confiança acústica mais limpa para entrar no SRT)
BREATHY_FILLER_JA_TOKENS: set[str] = {
    "あ", "ああ", "あっ", "んっ", "うん", "おん", "はぁ", "ふぅ",
}

# Respostas conversacionais ultracurtas legítimas em japonês (aizuchi, interjeições, confirmações e vocabulário JAV)
LEGITIMATE_SHORT_JA_UTTERANCES: set[str] = {
    "うん", "え", "え？", "はい", "何", "何？", "なに", "なに？", "そう",
    "マジ", "マジ？", "ほんま", "ほんま？", "ええ", "いや", "おん", "あ",
    "ああ", "ううん", "そうだね", "そっか", "わかった", "はい！", "えっ", "うん！",
    "だめ", "ダメ", "すごい", "スゴイ", "やばい", "ヤバい", "まって", "待って",
    "やだ", "イヤ", "いく", "イク", "あっ", "んっ", "はぁ", "ふぅ", "いい", "イイ", "もっと",
} | ALL_JAV_LEXICAL_TERMS | EMPHATIC_REPEATABLE_JA_TERMS


class MicroSegmentValidator:
    """
    Verifica a plausibilidade física da relação entre a duração temporal do áudio
    e a quantidade de texto gerado pelo ASR, sem descartar falas ultracurtas legítimas do japonês
    (incluindo contrações fonéticas e vocabulário intenso/sussurrado do perfil JAV).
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

        is_jav = getattr(FEATURE_FLAGS, "is_jav_profile", False)

        # 2. Exceção para falas conversacionais ultracurtas legítimas japonesas (ex: うん, はい, え？, だめっ, まってー, イク！)
        stripped_punct = clean_text.rstrip("?？！!。、…・")
        stripped_expressive = re.sub(r"[っッー〜~?？！!。、…・]+$", "", clean_text)
        is_legit_short = (
            clean_text in LEGITIMATE_SHORT_JA_UTTERANCES
            or stripped_punct in LEGITIMATE_SHORT_JA_UTTERANCES
            or (len(stripped_expressive) >= 2 and stripped_expressive in LEGITIMATE_SHORT_JA_UTTERANCES)
        )
        if is_legit_short and language == "ja":
            # Interjeições puras muito sujeitas a falso positivo em suspiros/respirações (ああ, うん, はぁ):
            # exigir sinal acústico limpo para não poluir o SRT quando o VAD está sensível a sussurros.
            if stripped_punct in BREATHY_FILLER_JA_TOKENS or stripped_expressive in BREATHY_FILLER_JA_TOKENS:
                if (
                    segment.confidence_score < 0.55
                    or segment.avg_logprob < -0.60
                    or segment.no_speech_prob > 0.22
                ):
                    return False, RejectionReason.MICRO_SEGMENT
                return True, None

            # Para palavras lexicais de >=2 chars no perfil JAV (sussurradas/ofegantes), tolerar confiança
            # ligeiramente menor (0.38) desde que não haja evidência forte de silêncio.
            # Para partículas/interjeições de 1 char (ex: "え"), manter rigor estrito (>= 0.50).
            if is_jav and len(stripped_expressive) >= 2:
                min_conf = 0.38
                max_no_speech = 0.55
                min_logprob = -1.05
            else:
                min_conf = 0.50
                max_no_speech = 0.45
                min_logprob = -0.90

            if segment.confidence_score < min_conf or (
                segment.no_speech_prob > max_no_speech and segment.avg_logprob < min_logprob
            ):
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

        # 4. Microsegmentos (< 250ms) com baixa confiança acústica ou texto excessivamente longo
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
