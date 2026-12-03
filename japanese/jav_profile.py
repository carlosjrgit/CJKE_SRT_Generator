"""
Perfil Acústico e Linguístico especializado para áudio de produções JAV (Japanese Adult Video).

Centraliza vocabulário explícito/coloquial, contrações fonéticas, expressões de ambiguidade
pragmática, repetições enfáticas legítimas, mapa de homófonos frequentes do Whisper, padrões
expandidos de vocalizações não-léxicas puras e filtros de fala secundária distante (TV/trens).
"""

import re


# ==============================================================================
# 1. PROMPT INICIAL E HOTWORDS PARA WHISPER (PERFIL JAV)
# ==============================================================================

# Mantido conciso (~45 tokens BPE) para não consumir a janela de 448 tokens do decoder Whisper
JAV_INITIAL_PROMPT = (
    "「自然な日本語の会話。句読点（、。）を含め、砕けた話し言葉、方言、囁き声も正確に記録します。」"
)

# Hotwords ultra-enxutas (~30 tokens BPE): apenas os termos de maior erro homófono no Whisper.
# ATENÇÃO: no faster-whisper, hotwords + initial_prompt são concatenados no prefixo sot_prev;
# listas longas (>100 tokens) esgotam a janela de 448 tokens e causam lentidão extrema (5x-10x).
JAV_HOTWORDS = "中出し 顔射 フェラ 乳首 ザーメン イっちゃう 気持ちいい ちんぽ まんこ 待って"


# ==============================================================================
# 2. LÉXICO JAV (VOCABULÁRIO EXPLÍCITO, COLOQUIAL, CONTRAÇÕES E PRAGMÁTICA)
# ==============================================================================

# Referências anatômicas e fluidos
JAV_ANATOMY_AND_FLUIDS: set[str] = {
    "ちんこ", "チンコ", "ちんぽ", "チンポ", "おちんちん", "ちんちん",
    "まんこ", "マンコ", "おまんこ", "オマンコ",
    "おっぱい", "オッパイ", "ちくび", "乳首",
    "お尻", "おしり", "ケツ", "けつ",
    "クリトリス", "クリ", "くり",
    "あそこ", "アソコ", "そこ", "ソコ",
    "精子", "せいし", "ザーメン",
    "濡れる", "ぬれる", "濡れてる", "ぬれてる", "濡れちゃう", "びしょびしょ",
}

# Atos, movimentos e atributos físicos
JAV_ACTS_AND_ATTRIBUTES: set[str] = {
    "セックス", "エッチ", "えっち",
    "入れる", "いれる", "入れて", "いれて", "入ってる", "はいってる", "入っちゃう",
    "出す", "だす", "出して", "だして", "出ちゃう", "でちゃう", "出そう", "でそう", "出しちゃう",
    "中出し", "なかだし", "顔射", "がんしゃ",
    "舐める", "なめる", "舐めて", "なめて", "フェラ", "フェラチオ",
    "突く", "つく", "突いて", "ついて", "奥", "おく", "奥まで", "おくまで",
    "硬い", "かたい", "固い", "大きい", "おおきい", "でかい", "太い", "ふとい",
    "激しい", "はげしい", "早い", "はやい", "速い", "ゆっくり",
}

# Prazer, orgasmo e perda de controle (incluindo contrações fonéticas comuns)
JAV_PLEASURE_AND_INTENSITY: set[str] = {
    "イク", "いく", "イく", "イッた", "いった",
    "イっちゃう", "いっちゃう", "イっちゃった", "いっちゃった",
    "イキそう", "いきそう", "イきそう",
    "気持ちいい", "きもちいい", "気持ちい", "きもちい", "きもちぃ", "きもい",
    "もっと", "モット", "すごい", "スゴイ", "すっごい", "すごく",
    "やばい", "ヤバい", "ヤバイ", "やばっ",
    "おかしくなる", "おかしくなっちゃう", "変になる", "へんになる", "変になっちゃう",
    "いい", "イイ", "いいよ", "熱い", "あつい", "痛い", "いたい", "無理", "むり", "ムリ",
}

# Expressões com forte ambiguidade pragmática dependente de entonação
JAV_PRAGMATIC_EXPRESSIONS: set[str] = {
    "ダメ", "だめ", "だめぇ", "ダメぇ",
    "やめて", "ヤメテ", "止めて", "やめろ", "やだ", "ヤダ", "いや", "イヤ", "いやだ",
    "待って", "まって", "マッテ", "ちょっと待って",
    "恥ずかしい", "はずかしい",
    "お願い", "おねがい", "お願いします",
    "ごめんなさい", "ごめん", "許して", "ゆるして",
}

# Contrações fonéticas e coloquiais comuns na fala intensa / ofegante
JAV_PHONETIC_CONTRACTIONS: set[str] = {
    "きもちい", "気持ちい", "きもちぃ", "きもちー",
    "いっちゃう", "イっちゃう", "いっちゃった", "イっちゃった",
    "いきそう", "イキそう", "イきそう",
    "ぬれてる", "濡れてる", "はいってる", "入ってる",
    "でちゃう", "出ちゃう", "だしちゃう", "出しちゃう", "でそう", "出そう",
    "おかしくなっちゃう", "変になっちゃう",
    "だめっ", "まってっ", "やめてっ", "いくっ", "やだっ", "すごっ", "やばっ",
    "ちまう", "ちまった", "てく", "てる", "てた", "ちゃう", "ちゃった", "じゃう", "じゃった",
}

# União completa do vocabulário legítimo do domínio JAV
ALL_JAV_LEXICAL_TERMS: set[str] = (
    JAV_ANATOMY_AND_FLUIDS
    | JAV_ACTS_AND_ATTRIBUTES
    | JAV_PLEASURE_AND_INTENSITY
    | JAV_PRAGMATIC_EXPRESSIONS
    | JAV_PHONETIC_CONTRACTIONS
)


# ==============================================================================
# 3. REPETIÇÕES ENFÁTICAS LEGÍTIMAS (SEÇÃO 3: REPETIÇÕES RÁPIDAS NA FALA)
# ==============================================================================

# Termos que na fala intensa JAV são legitimamente repetidos 2 a 4 vezes seguidas
# (ex: "ダメダメダメ", "まってまって", "イクイクイク", "やめてやめて", "もっともっと")
EMPHATIC_REPEATABLE_JA_TERMS: set[str] = {
    "ダメ", "だめ", "待って", "まって", "イク", "いく", "イく",
    "やめて", "やめろ", "いや", "イヤ", "やだ", "ヤダ",
    "もっと", "すごい", "スゴイ", "やばい", "ヤバい",
    "いい", "イイ", "そこ", "奥", "おく", "あそこ",
    "無理", "むり", "ムリ", "痛い", "いたい", "熱い", "あつい",
    "早い", "はやい", "速い", "激しい", "はげしい", "ゆっくり",
    "気持ちいい", "きもちいい", "気持ちい", "きもちい",
    "お願い", "おねがい", "ごめん", "許して", "ゆるして",
    "ちがう", "違う", "ちょっと", "はい", "うん", "そう",
    "出して", "だして", "入れて", "いれて", "突いて", "ついて", "舐めて", "なめて",
    "出る", "でる", "出そう", "でそう", "イキそう", "いきそう", "イっちゃう", "いっちゃう",
    "恥ずかしい", "はずかしい", "おかしい",
}


# ==============================================================================
# 4. MAPA DE HOMÓFONOS SUSPEITOS DO WHISPER EM CONTEXTO JAV
# ==============================================================================

# Erros clássicos onde o Whisper substitui termos adultos por homófonos neutros/estranhos.
# Usado pelo validador para sinalizar `is_suspicious=True` para revisão contextual pelo LLM
# (nunca substitui cegamente sem contexto!).
JAV_SUSPICIOUS_HOMOPHONES: dict[str, tuple[str, str]] = {
    "中田氏": ("中出し", "Possível homófono ASR: '中田氏' -> '中出し'"),
    "中田": ("中出し", "Possível homófono ASR em fala íntima: '中田' -> '中出し'"),
    "万個": ("まんこ", "Possível homófono ASR: '万個' -> 'まんこ'"),
    "万古": ("まんこ", "Possível homófono ASR: '万古' -> 'まんこ'"),
    "地区美": ("乳首", "Possível homófono ASR: '地区美' -> '乳首'"),
    "竹美": ("乳首", "Possível homófono ASR: '竹美' -> '乳首'"),
    "進歩": ("ちんぽ", "Possível homófono ASR em fala íntima: '進歩' -> 'ちんぽ'"),
    "チンポコ": ("ちんぽ", "Variação coloquial/ASR próxima de 'ちんぽ'"),
    "顔車": ("顔射", "Possível homófono ASR: '顔車' -> '顔射'"),
    "感謝して": ("顔射して", "Possível homófono ASR: '感謝して' -> '顔射して'"),
    "ラーメン出して": ("ザーメン出して", "Possível homófono ASR: 'ラーメン' -> 'ザーメン'"),
    "ヘラして": ("フェラして", "Possível homófono ASR: 'ヘラ' -> 'フェラ'"),
}


# ==============================================================================
# 5. VOCALIZAÇÕES NÃO-LÉXICAS PURAS VS. FUSÃO COM FALA ARTICULADA (SEÇÃO 2)
# ==============================================================================

# Padrões de vocalizações puramente não-léxicas (gemidos, suspiros, respiração ofegante)
# SEM nenhuma palavra real misturada.
PURE_NON_LEXICAL_JA_PATTERNS: list[str] = [
    # Vogais e prolongamentos puros (ex: あああ, んっ, あぁ〜, おぉっ, うぅ…)
    r"^[あぁアァいぃイィうぅウゥえぇエェおぉオォんンっッー〜~\.\,\s\!\?！？…・]+$",
    # Respirações, suspiros e ofegos puros (ex: はぁはぁ, ふぅ…ふぅ…, はっはっ, ひゃっ)
    r"^(?:[はハふフへヘほホひヒ][ぁぃぅぇぉァィゥェォっッー〜~]*[\s\.\,、。!\?！？…・]*)+$",
    # Gemidos de esforço/garganta puros (ex: うぐぅ, くぅっ, あんっ, んぁっ, あっあっ, んっんっ, ふぁっ)
    r"^(?:(?:[うウくクぐグあアんンふフひヒやヤ][っッ]?[ぁぃぅぇぉァィゥェォんンくグぐゃゅょャュョ]*[っッー〜~]*)[\s\.\,、。!\?！？…・]*)+$",
]

# Respostas conversacionais reais muito curtas que NÃO devem ser confundidas com gemidos puros
# quando aparecem de forma limpa (não alongadas/repetitivas como gemido)
CONVERSATIONAL_BACKCHANNEL_EXCEPTIONS: set[str] = {
    "うん", "うん！", "うん。", "ううん", "ええ", "はい", "はい！", "あ", "ああ", "え", "え？", "えっ", "おん",
}

# Padrões de fala secundária distante (anúncios formais de trem/metrô/ônibus/TV — Seção 6)
BACKGROUND_ANNOUNCEMENT_PATTERNS: list[str] = [
    r"まもなく.*(?:電車|列車|バス).*(?:参ります|到着|発車)",
    r"黄色い(?:点字ブロック|線)の内側",
    r"お出口は(?:右|左)側です",
    r"ドアが閉まります(?:ご注意ください)?",
    r"次は.*に止まります",
    r"本日も.*をご利用(?:いただき|くださいまして)ありがとう",
    r"駆け込み乗車はおやめください",
    r"優先席付近では.*電源",
]


def contains_real_lexical_content(text: str) -> bool:
    """
    Verifica se um segmento contém fala articulada/léxica real (mesmo se fundida
    com gemidos ou respirações, como 'あっ、ダメ…' ou 'はぁ…気持ちいい').
    """
    clean = text.strip()
    if not clean:
        return False

    # Presença de qualquer Kanji indica conteúdo lexical articulado
    if re.search(r"[一-龯々]", clean):
        return True

    # Presença de termo conhecido do léxico JAV ou repetição enfática
    for term in ALL_JAV_LEXICAL_TERMS:
        if term in clean:
            return True

    for term in EMPHATIC_REPEATABLE_JA_TERMS:
        if term in clean:
            return True

    # Remover prefixos/sufixos comuns de gemido/respiração e pontuação para ver se sobra palavra real
    stripped = re.sub(
        r"[\s\.\,、。!\?！？…・\-ー〜~]+",
        "",
        clean,
    )
    if not stripped:
        return False

    # Se não bater em nenhum padrão puramente não-léxico, possui conteúdo lexical
    return not is_pure_non_lexical_vocalization(clean)


def is_pure_non_lexical_vocalization(text: str) -> bool:
    """
    Retorna True SOMENTE se o texto inteiro for uma vocalização não-léxica pura
    (gemido, suspiro, respiração ofegante) sem palavras articuladas fundidas.
    """
    clean = text.strip()
    if not clean:
        return True

    # Qualquer Kanji imediatamente descarta a hipótese de vocalização pura
    if re.search(r"[一-龯々]", clean):
        return False

    # Sequência repetitiva de uma única vogal/som (ex: "いいいい", "ああああ") é não-léxica pura
    stripped_core = re.sub(r"[\s\.\,、。!\?！？…・\-ー〜~っッ]+", "", clean)
    if len(stripped_core) >= 3 and len(set(stripped_core)) == 1 and stripped_core[0] in "あぁアァいぃイィうぅウゥえぇエェおぉオォんン":
        return True

    # Se contiver qualquer termo lexical conhecido do JAV/japonês, é fala (mesmo misturada com gemido)
    for term in ALL_JAV_LEXICAL_TERMS:
        if len(term) >= 2 and term in clean:
            return False

    # Proteção para respostas conversacionais legítimas isoladas (ex: "うん", "え？", "はい")
    no_punct = clean.rstrip("。、…！？!? ")
    if clean in CONVERSATIONAL_BACKCHANNEL_EXCEPTIONS or no_punct in CONVERSATIONAL_BACKCHANNEL_EXCEPTIONS:
        return False

    # Verificar contra padrões puramente não-léxicos
    for pat in PURE_NON_LEXICAL_JA_PATTERNS:
        if re.match(pat, clean):
            return True

    return False


def is_legitimate_emphatic_repetition(text: str) -> bool:
    """
    Detecta se o texto é uma repetição enfática natural da fala japonesa intensa
    (ex: 'ダメダメダメ', 'まってまって', 'イクイクイク', 'もっともっと', 'やめて、やめて！'),
    permitindo de 2 até 4 repetições e bloqueando loops degenerados do Whisper (5+ repetições).
    """
    clean = re.sub(r"[\s\.\,、。!\?！？…・\-ー〜~っッ]+", "", text.strip())
    if not clean:
        return False

    for term in EMPHATIC_REPEATABLE_JA_TERMS:
        term_norm = re.sub(r"[っッー〜~]+", "", term)
        if not term_norm or len(term_norm) < 2:
            continue
        # Verificar se a string é composta por 2 a 4 repetições do termo (ou se o termo
        # se repete 2-4x dentro de uma fala curta enfática)
        count = clean.count(term_norm)
        if 2 <= count <= 4:
            remainder = clean.replace(term_norm, "")
            # Se o restante for vazio ou apenas pequenas interjeições/partículas (<= 4 chars)
            if len(remainder) <= 4:
                return True

    return False


def is_distant_background_announcement(text: str) -> bool:
    """
    Identifica anúncios formais gravados em alto-falantes de transporte público (trem/metrô/ônibus)
    que frequentemente entram como fala secundária em locações externas (Seção 6).
    """
    clean = text.strip()
    if not clean:
        return False
    for pat in BACKGROUND_ANNOUNCEMENT_PATTERNS:
        if re.search(pat, clean):
            return True
    return False


def detect_jav_homophone_anomalies(text: str) -> list[str]:
    """
    Retorna lista de avisos de possíveis erros de homófono do Whisper em contexto JAV
    para sinalizar revisão contextual pelo LLM local.
    """
    warnings: list[str] = []
    clean = text.strip()
    if not clean:
        return warnings

    for wrong, (_candidate, reason) in JAV_SUSPICIOUS_HOMOPHONES.items():
        if wrong in clean:
            warnings.append(reason)

    return warnings
