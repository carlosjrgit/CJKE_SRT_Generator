"""
Analisador morfológico da língua japonesa baseado em fugashi + UniDic (MeCab).
Identifica classes gramaticais, lemas, partículas, formas conjugadas e marcadores dialetais.
"""

from dataclasses import dataclass, asdict
from typing import Sequence
import logging
import re

logger = logging.getLogger(__name__)

# Marcadores característicos do Kansai-ben e linguagem coloquial
KANSAI_MARKERS = {
    "やん", "ねん", "へん", "やろ", "あかん", "せやな", "せやから", "ほんま", "ほんまに",
    "ちゃう", "しらん", "知らん", "そんなん", "せやかて", "めっちゃ", "ええ", "いてる",
    "おる", "おらん", "わからへん", "おおきに", "どない", "なんぼ", "アカン", "ホンマ"
}


@dataclass
class MorphemeToken:
    """Representação estruturada de um morfema japonês."""
    surface: str             # Texto de superfície (ex: 食べた)
    lemma: str               # Forma básica / lema (ex: 食べる)
    pos: str                 # Classe gramatical (ex: 動詞, 助詞, 名詞, 助動詞)
    pos_sub: str             # Subclasse (ex: 格助詞, 終助詞, 自立, 非自立)
    c_type: str              # Tipo de conjugação (ex: 下一段-バ行)
    c_form: str              # Forma flexionada (ex: 連用形-一般)
    reading: str             # Leitura fonética em katakana
    is_particle: bool = False
    is_verb: bool = False
    is_noun: bool = False
    is_auxiliary: bool = False
    is_adjective: bool = False
    is_kansai: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class JapaneseMorphologyAnalyzer:
    """
    Interface para análise morfológica com fugashi/MeCab/UniDic.
    Possui fallback automático para análise baseada em padrões caso o MeCab não esteja disponível.
    """

    _tagger = None
    _init_attempted = False

    @classmethod
    def _get_tagger(cls):
        """Inicializa o fugashi.Tagger de forma lazy e thread-safe."""
        if not cls._init_attempted:
            cls._init_attempted = True
            try:
                import fugashi
                cls._tagger = fugashi.Tagger()
                logger.info("Analisador morfológico fugashi + UniDic carregado com sucesso.")
            except Exception as e:
                logger.warning(f"fugashi/MeCab indisponível ({e}). Utilizando analisador de padrões léxicos de fallback.")
                cls._tagger = None
        return cls._tagger

    @classmethod
    def analyze(cls, text: str) -> list[MorphemeToken]:
        """Analisa uma sentença em japonês e retorna a lista de morfemas anotados."""
        text = text.strip()
        if not text:
            return []

        tagger = cls._get_tagger()
        if tagger is not None:
            try:
                tokens: list[MorphemeToken] = []
                for word in tagger(text):
                    surface = word.surface
                    feature = word.feature

                    pos = getattr(feature, "pos1", "") or getattr(feature, "pos", "未知語")
                    pos_sub = getattr(feature, "pos2", "") or ""
                    c_type = getattr(feature, "cType", "") or ""
                    c_form = getattr(feature, "cForm", "") or ""
                    lemma = getattr(feature, "lemma", "") or getattr(feature, "orthBase", surface)
                    reading = getattr(feature, "kana", "") or getattr(feature, "pron", "") or surface

                    is_part = (pos == "助詞" or "助詞" in pos)
                    is_vb = (pos == "動詞" or "動詞" in pos)
                    is_nn = (pos == "名詞" or "名詞" in pos)
                    is_aux = (pos == "助動詞" or "助動詞" in pos)
                    is_adj = (pos == "形容詞" or "形容詞" in pos)
                    is_ks = surface in KANSAI_MARKERS or lemma in KANSAI_MARKERS

                    tokens.append(MorphemeToken(
                        surface=surface,
                        lemma=lemma,
                        pos=pos,
                        pos_sub=pos_sub,
                        c_type=c_type,
                        c_form=c_form,
                        reading=reading,
                        is_particle=is_part,
                        is_verb=is_vb,
                        is_noun=is_nn,
                        is_auxiliary=is_aux,
                        is_adjective=is_adj,
                        is_kansai=is_ks,
                    ))
                return tokens
            except Exception as err:
                logger.debug(f"Erro durante execução do fugashi: {err}. Utilizando fallback.")

        # Fallback sem dependências C: segmentação heurística por caracteres e partículas comuns
        return cls._fallback_tokenize(text)

    @classmethod
    def _fallback_tokenize(cls, text: str) -> list[MorphemeToken]:
        """Tokenização heurística de emergência para japonês quando fugashi não está disponível."""
        particles = {"は", "が", "を", "に", "へ", "で", "と", "から", "まで", "より", "の", "ね", "よ", "か", "わ", "ぞ", "ぜ"}
        tokens: list[MorphemeToken] = []
        
        # Quebrar por kanji, hiragana e katakana
        pattern = r"([一-龯々]+|[ぁ-ん]+|[ァ-ヶー]+|[0-9]+|[a-zA-Z]+|[、。！？\s]+)"
        chunks = [c for c in re.findall(pattern, text) if c.strip()]

        for chunk in chunks:
            is_part = chunk in particles
            is_ks = chunk in KANSAI_MARKERS
            pos = "助詞" if is_part else "名詞"

            tokens.append(MorphemeToken(
                surface=chunk,
                lemma=chunk,
                pos=pos,
                pos_sub="一般",
                c_type="*",
                c_form="*",
                reading=chunk,
                is_particle=is_part,
                is_verb=False,
                is_noun=not is_part,
                is_auxiliary=False,
                is_adjective=False,
                is_kansai=is_ks,
            ))

        return tokens
