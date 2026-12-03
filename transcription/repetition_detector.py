"""
Detector especializado de repetições extremas, loops de auto-atenção e sequências degeneradas.
Diferencia loops artificiais do Whisper de repetições lexicais e enfáticas legítimas do japonês
(ex: いやいや, ドキドキ, ダメダメダメ, まってまって, イクイク, もっともっと).
"""

import logging
import re
from difflib import SequenceMatcher

from core.config import FEATURE_FLAGS
from japanese.jav_profile import (
    is_legitimate_emphatic_repetition,
    contains_real_lexical_content,
)

logger = logging.getLogger(__name__)

# Palavras e expressões do japonês que contêm repetições lexicais 100% naturais
NATURAL_REPETITIONS = {
    "いやいや", "まあまあ", "ドキドキ", "ワクワク", "バイバイ", "どんどん",
    "ますます", "だんだん", "いろいろ", "ニコニコ", "ペコペコ", "キラキラ",
    "ピカピカ", "ワイワイ", "ぎりぎり", "ギリギリ", "イライラ", "ばらばら",
    "バラバラ", "ごろごろ", "ゴロゴロ", "さらさら", "サラサラ", "つるつる",
    "ツルツル", "ふわふわ", "フワフワ", "もぐもぐ", "モグモグ", "ばたばた",
    "バタバタ", "がたがた", "ガタガタ", "ぞくぞく", "ゾクゾク", "日々",
    "人々", "時々", "度々", "近々", "元々", "少々", "別々", "段々", "様々",
    "びしょびしょ", "ぬるぬる", "ぐちょぐちょ", "とろとろ", "ぱんぱん",
    "ダメダメ", "だめだめ", "まってまって", "待って待って", "やだやだ",
    "もっともっと", "すごいすごい", "やばいやばい", "いくいく", "イクイク",
    "やめてやめて", "いいいい", "そこそこ", "むりむり", "無理無理",
}


class RepetitionDetector:
    """
    Identifica padrões de repetição cíclica e degeneração de texto gerados pelo Whisper,
    preservando repetições enfáticas naturais e alongamentos expressivos de vogais na fala JAV.
    """

    @classmethod
    def is_extreme_repetition(cls, text: str) -> tuple[bool, str | None]:
        """
        Analisa o texto e retorna (True, motivo) se for uma repetição degenerada.
        """
        raw_text = text.strip()
        if not raw_text:
            return True, "Texto vazio"

        is_jav = getattr(FEATURE_FLAGS, "is_jav_profile", False)

        # Se for exatamente uma repetição lexical natural permitida
        clean_no_punct = re.sub(r"[\s\.,、。!?！？…\-\〜~]+", "", raw_text)
        if clean_no_punct in NATURAL_REPETITIONS:
            return False, None

        # Se for uma repetição enfática legítima (2 a 4x) no contexto JAV (ex: "ダメダメダメ", "まってまってまって")
        if is_jav and is_legitimate_emphatic_repetition(raw_text):
            return False, None

        # 1. Checagem de ondas, traços de prolongamento ou pontuação excessiva (ex: あ〜〜〜〜〜〜)
        # No perfil JAV, alongamentos expressivos moderados (4 a 6 marcas) em palavras lexicais reais
        # (ex: "気持ちい〜〜〜〜", "ダメーーーー") são preservados; sequências puramente degeneradas ou >6 são rejeitadas.
        wave_and_prolong = re.findall(r"[〜~\-ー]{4,}", raw_text)
        if wave_and_prolong:
            max_run = max(len(m) for m in wave_and_prolong)
            if not (is_jav and max_run <= 6 and contains_real_lexical_content(raw_text)):
                return True, f"Sequência excessiva de caracteres de prolongamento ({wave_and_prolong[0]})"

        # 2. Caractere único repetido 4+ vezes consecutivas (ex: あああああ, らららら, うううう)
        # No perfil JAV, permite alongamento vocal moderado com 'ー' (até 6x) em palavras lexicais reais (ex: "ダメーーーー")
        single_char_loop = re.search(r"(.)\1{3,}", clean_no_punct)
        if single_char_loop:
            char = single_char_loop.group(1)
            run_len = len(single_char_loop.group(0))
            is_allowed_jav_elongation = (
                is_jav and char == "ー" and run_len <= 6 and contains_real_lexical_content(raw_text)
            )
            if char not in ("w", "W", "草") and not is_allowed_jav_elongation:
                return True, f"Loop de caractere único repetido ('{char}' x {run_len})"

        # 3. Baixa diversidade de caracteres únicos em strings médias/longas (ex: うぅぅぅぅぅぅぅぅぅぅぅ)
        # Desconsiderar traços de prolongamento moderados em palavras lexicais JAV
        diversity_target = re.sub(r"ー{1,6}$", "", clean_no_punct) if (is_jav and contains_real_lexical_content(raw_text)) else clean_no_punct
        if len(diversity_target) >= 6:
            unique_chars = set(diversity_target)
            diversity_ratio = len(unique_chars) / len(diversity_target)
            if diversity_ratio <= 0.30:
                return True, f"Diversidade lexical extremamente baixa ({len(unique_chars)} caracteres únicos em {len(diversity_target)} letras)"

        # 4. N-gramas repetitivos (loops de 2, 3, 4, 5 caracteres, ex: なになになに, ららら, うらうらうら)
        if len(clean_no_punct) >= 6:
            for n in [2, 3, 4, 5]:
                for i in range(len(clean_no_punct) - n * 2 + 1):
                    ngram = clean_no_punct[i:i+n]
                    if ngram in NATURAL_REPETITIONS:
                        continue
                    # Se o n-grama se repete 3 ou mais vezes na sequência
                    pattern = f"({re.escape(ngram)})" + r"\1{2,}"
                    match = re.search(pattern, clean_no_punct)
                    if match:
                        return True, f"Loop de n-grama repetitivo ('{ngram}' repetido {match.group(0)})"

        # 5. Repetição cíclica de metades de frase (ex: "これはテストです これはテストです")
        words = raw_text.split()
        if len(words) >= 4:
            half = len(words) // 2
            first_half = " ".join(words[:half])
            second_half = " ".join(words[half:half*2])
            if SequenceMatcher(None, first_half, second_half).ratio() > 0.90:
                return True, "Frase cíclica duplicada na mesma fala"

        return False, None
