"""
Detector especializado de repetições extremas, loops de auto-atenção e sequências degeneradas.
Diferencia loops artificiais do Whisper de repetições lexicais legítimas do japonês (ex: いやいや, ドキドキ).
"""

from typing import Sequence
import logging
import re
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)

# Palavras e expressões do japonês que contêm repetições lexicais 100% naturais
NATURAL_REPETITIONS = {
    "いやいや", "まあまあ", "ドキドキ", "ワクワク", "バイバイ", "どんどん",
    "ますます", "だんだん", "いろいろ", "ニコニコ", "ペコペコ", "キラキラ",
    "ピカピカ", "ワイワイ", "ぎりぎり", "ギリギリ", "イライラ", "ばらばら",
    "バラバラ", "ごろごろ", "ゴロゴロ", "さらさら", "サラサラ", "つるつる",
    "ツルツル", "ふわふわ", "フワフワ", "もぐもぐ", "モグモグ", "ばたばた",
    "バタバタ", "がたがた", "ガタガタ", "ぞくぞく", "ゾクゾク", "日々",
    "人々", "時々", "度々", "近々", "元々", "少々", "別々", "段々", "様々"
}


class RepetitionDetector:
    """
    Identifica padrões de repetição cíclica e degeneração de texto gerados pelo Whisper.
    """

    @classmethod
    def is_extreme_repetition(cls, text: str) -> tuple[bool, str | None]:
        """
        Analisa o texto e retorna (True, motivo) se for uma repetição degenerada.
        """
        raw_text = text.strip()
        if not raw_text:
            return True, "Texto vazio"

        # Se for exatamente uma repetição lexical natural permitida
        clean_no_punct = re.sub(r"[\s\.,、。!?！？…\-\〜~]+", "", raw_text)
        if clean_no_punct in NATURAL_REPETITIONS:
            return False, None

        # 1. Checagem de ondas, traços de prolongamento ou pontuação excessiva (ex: あ〜〜〜〜〜〜, ………)
        wave_and_prolong = re.findall(r"[〜~\-ー]{4,}", raw_text)
        if wave_and_prolong:
            return True, f"Sequência excessiva de caracteres de prolongamento ({wave_and_prolong[0]})"

        # 2. Caractere único repetido 4+ vezes consecutivas (ex: あああああ, らららら, うううう)
        single_char_loop = re.search(r"(.)\1{3,}", clean_no_punct)
        if single_char_loop:
            char = single_char_loop.group(1)
            # Exceção para pontuação simples se curta
            if char not in ("w", "W", "草"):
                return True, f"Loop de caractere único repetido ('{char}' x {len(single_char_loop.group(0))})"

        # 3. Baixa diversidade de caracteres únicos em strings médias/longas (ex: うぅぅぅぅぅぅぅぅぅぅぅ)
        if len(clean_no_punct) >= 6:
            unique_chars = set(clean_no_punct)
            diversity_ratio = len(unique_chars) / len(clean_no_punct)
            if diversity_ratio <= 0.30:
                return True, f"Diversidade lexical extremamente baixa ({len(unique_chars)} caracteres únicos em {len(clean_no_punct)} letras)"

        # 4. N-gramas repetitivos (loops de 2, 3, 4 caracteres, ex: なになになに, ららら, うらうらうら)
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
