"""
Motor de segmentação inteligente de legendas por idioma (JA, ZH, KO, EN).
Controla CPL (Caracteres por Linha), quebra por pontuação, pausas acústicas e CPS.
"""

from typing import Sequence
import logging
import re

from core.config import LANGUAGE_PRESETS, LanguageConfig
from subtitles.models import TranscriptionSegment, SubtitleBlock, WordTiming
from subtitles.timing_fixer import TimingFixer

logger = logging.getLogger(__name__)


class SubtitleSegmenter:
    """Transforma segmentos brutos do ASR em blocos de legenda legíveis e confortáveis."""

    def __init__(self, language_code: str = "en"):
        self.config: LanguageConfig = LANGUAGE_PRESETS.get(language_code, LANGUAGE_PRESETS["en"])

    def segment(self, segments: Sequence[TranscriptionSegment]) -> list[SubtitleBlock]:
        """Processa a lista de segmentos do ASR e gera blocos de legenda otimizados."""
        if not segments:
            return []

        # 1. Pré-filtrar segmentos vazios ou ruídos puros (utilizando final_text)
        valid_segments = [s for s in segments if s.final_text and s.final_text.strip()]
        if not valid_segments:
            return []

        raw_blocks: list[SubtitleBlock] = []
        block_idx = 1

        for seg in valid_segments:
            text = seg.final_text.strip()
            
            # Se reviewed_text alterou o texto original, não forçar word timestamps antigos
            # que não correspondem mais às novas palavras/morfemas revisados.
            text_was_reviewed = (seg.reviewed_text is not None and seg.reviewed_text.strip() != seg.text.strip())

            # Se o segmento tiver palavras detalhadas, for longo e o texto não tiver sido substituído:
            if seg.words and len(seg.words) > 1 and not text_was_reviewed:
                sub_blocks = self._split_segment_by_words(seg)
                for sb in sub_blocks:
                    formatted_text = self._format_lines(sb["text"])
                    if formatted_text:
                        raw_blocks.append(SubtitleBlock(
                            index=block_idx,
                            start=sb["start"],
                            end=sb["end"],
                            text=formatted_text
                        ))
                        block_idx += 1
            elif len(re.sub(r"\s+", "", text) if self.config.is_cjk else text) > (self.config.max_cpl * self.config.max_lines):
                # Segmento longo sem word_timestamps (ex: Kotoba-Whisper v2.0): dividir por pontuação/morfemas
                sub_blocks = self._split_text_segment_proportionally(seg, text)
                for sb in sub_blocks:
                    formatted_text = self._format_lines(sb["text"])
                    if formatted_text:
                        raw_blocks.append(SubtitleBlock(
                            index=block_idx,
                            start=sb["start"],
                            end=sb["end"],
                            text=formatted_text
                        ))
                        block_idx += 1
            else:
                formatted_text = self._format_lines(text)
                if formatted_text:
                    # Usar word timestamp se disponível e não-revisado, senão timestamp global do segmento
                    start_t = seg.words[0].start if (seg.words and not text_was_reviewed) else seg.start
                    end_t = seg.words[-1].end if (seg.words and not text_was_reviewed) else seg.end
                    raw_blocks.append(SubtitleBlock(
                        index=block_idx,
                        start=start_t,
                        end=end_t,
                        text=formatted_text
                    ))
                    block_idx += 1

        # 2. Mesclar microfragmentos órfãos (evita legendas piscantes de poucas palavras)
        stitched_blocks = self._stitch_short_blocks(raw_blocks)

        # 3. Pós-processamento: ajustar sobreposições temporais e durações via TimingFixer
        return self._post_process_timing(stitched_blocks)

    # Caracteres que JAMAIS devem iniciar uma nova linha ou novo bloco em japonês
    _JA_NO_LINE_START = set("?？!！。、,，…・ー〜~っッぁぃぅぇぉァィゥェォゃゅょャュョ")

    @staticmethod
    def _get_ja_morpheme_boundaries(full_text: str) -> set[int]:
        """Retorna os índices de fim de morfemas válidos (MeCab/fugashi) para evitar cortes no meio de palavras."""
        boundaries: set[int] = set()
        try:
            from japanese.morphology import JapaneseMorphologyAnalyzer
            tokens = JapaneseMorphologyAnalyzer.analyze(full_text)
            pos = 0
            for tok in tokens:
                pos += len(tok.surface)
                boundaries.add(pos)
        except Exception:
            pass
        return boundaries

    def _split_text_segment_proportionally(self, seg: TranscriptionSegment, text: str) -> list[dict]:
        """
        Divide segmentos longos sem word_timestamps (ex: Kotoba-Whisper v2.0) em blocos
        ergonômicos respeitando pontuação e morfemas MeCab, distribuindo timestamps
        proporcionalmente ao comprimento de cada trecho.
        """
        max_block = self.config.max_cpl * self.config.max_lines
        clean = re.sub(r"\s+", "", text) if self.config.is_cjk else text.strip()
        if not clean:
            return []

        if self.config.code == "ja":
            try:
                from japanese.morphology import JapaneseMorphologyAnalyzer
                tokens = [t.surface for t in JapaneseMorphologyAnalyzer.analyze(clean)]
            except Exception:
                tokens = list(clean)
        elif self.config.is_cjk:
            tokens = list(clean)
        else:
            tokens = clean.split()

        chunks: list[str] = []
        buf: list[str] = []
        buf_len = 0
        joiner = "" if self.config.is_cjk else " "

        for i, tok in enumerate(tokens):
            buf.append(tok)
            buf_len += len(tok) + (0 if self.config.is_cjk else 1)

            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            nxt_forbidden = self.config.code == "ja" and bool(nxt) and nxt[0] in self._JA_NO_LINE_START
            ends_major = any(tok.endswith(p) for p in self.config.punctuation_marks)

            if (ends_major and buf_len >= int(self.config.max_cpl * 0.6) and not nxt_forbidden) or (
                buf_len >= max_block and not nxt_forbidden
            ):
                chunks.append(joiner.join(buf).strip())
                buf = []
                buf_len = 0

        if buf:
            chunks.append(joiner.join(buf).strip())

        if not chunks:
            return [{"text": clean, "start": seg.start, "end": seg.end}]

        total_chars = max(1, sum(len(c) for c in chunks))
        total_dur = max(0.2, seg.end - seg.start)
        cursor = seg.start
        result: list[dict] = []
        for idx, ch in enumerate(chunks):
            if idx == len(chunks) - 1:
                en = seg.end
            else:
                dur = total_dur * (len(ch) / total_chars)
                en = min(seg.end, cursor + max(0.25, dur))
            result.append({"text": ch, "start": cursor, "end": en})
            cursor = en

        return result

    def _split_segment_by_words(self, seg: TranscriptionSegment) -> list[dict]:
        """
        Divide um segmento longo em unidades menores usando pontuação, pausas acústicas
        e fronteiras morfológicas (MeCab para japonês), impedindo cortes no meio de palavras
        como '紹|介' ou 'マッサ|ージ' e evitando pontuação órfã no início do bloco seguinte.
        """
        sub_blocks: list[dict] = []
        words = seg.words
        max_block_chars = self.config.max_cpl * self.config.max_lines

        # Para japonês, mapear fronteiras reais de palavras via MeCab no texto contínuo
        ja_boundaries: set[int] = set()
        if self.config.code == "ja":
            full_clean = "".join(w.word.strip() for w in words)
            ja_boundaries = self._get_ja_morpheme_boundaries(full_clean)

        curr_words: list[WordTiming] = []
        curr_text_len = 0
        global_ja_pos = 0

        for i, w in enumerate(words):
            word_str = w.word
            word_clean = word_str.strip()
            curr_words.append(w)
            curr_text_len += len(word_clean) if self.config.is_cjk else len(word_str)
            global_ja_pos += len(word_clean)

            # Verificar próximo token (para nunca quebrar antes de pontuação ou no meio de palavra)
            next_clean = words[i + 1].word.strip() if (i + 1 < len(words)) else ""
            next_starts_forbidden = (
                self.config.code == "ja"
                and bool(next_clean)
                and next_clean[0] in self._JA_NO_LINE_START
            )
            is_valid_morph_boundary = (
                (not ja_boundaries)
                or (global_ja_pos in ja_boundaries)
                or (i + 1 == len(words))
            )

            # Verificar se há pontuação forte/secundária no final do token atual
            ends_with_major_punct = any(word_clean.endswith(p) for p in self.config.punctuation_marks)
            ends_with_sec_punct = any(word_clean.endswith(p) for p in self.config.secondary_punctuation)

            # Verificar pausa acústica com a próxima palavra
            has_acoustic_pause = False
            if i + 1 < len(words):
                pause = words[i + 1].start - w.end
                if pause >= 0.35:
                    has_acoustic_pause = True

            # Decidir se deve fechar o bloco aqui (respeitando fronteira de palavra/pontuação)
            should_break = False
            if ends_with_major_punct and not next_starts_forbidden:
                should_break = True
            elif ends_with_sec_punct and curr_text_len >= self.config.max_cpl and not next_starts_forbidden:
                should_break = True
            elif has_acoustic_pause and curr_text_len >= (self.config.max_cpl * 0.8) and is_valid_morph_boundary and not next_starts_forbidden:
                should_break = True
            elif curr_text_len >= max_block_chars and is_valid_morph_boundary and not next_starts_forbidden:
                should_break = True
            elif curr_text_len >= (max_block_chars + 6) and not next_starts_forbidden:
                # Teto de segurança caso haja palavra/sequência muito longa sem fronteira
                should_break = True

            if should_break and curr_words:
                text_block = self._combine_words_text(curr_words)
                sub_blocks.append({
                    "text": text_block,
                    "start": curr_words[0].start,
                    "end": curr_words[-1].end,
                })
                curr_words = []
                curr_text_len = 0

        # Palavras restantes
        if curr_words:
            text_block = self._combine_words_text(curr_words)
            sub_blocks.append({
                "text": text_block,
                "start": curr_words[0].start,
                "end": curr_words[-1].end,
            })

        return sub_blocks

    def _combine_words_text(self, words: list[WordTiming]) -> str:
        """Combina palavras respeitando a presença ou ausência de espaços (CJK vs Ocidental)."""
        if self.config.is_cjk:
            # Em Japonês/Chinês, remover espaços artificiais entre tokens
            raw_text = "".join(w.word.strip() for w in words)
            return raw_text
        else:
            # Em Inglês/Coreano, concatenar palavras
            result = []
            for w in words:
                word_clean = w.word.strip()
                if word_clean:
                    result.append(word_clean)
            return " ".join(result)

    def _format_lines(self, text: str) -> str:
        """Quebra o texto em no máximo 2 linhas respeitando CPL e pontuação."""
        text = text.strip()
        if not text:
            return ""

        # Se o texto já tem quebras manuais e não excede linhas
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if len(lines) <= self.config.max_lines and all(len(l) <= self.config.max_cpl for l in lines):
            return "\n".join(lines)

        # Se for idioma CJK (Japonês/Chinês)
        if self.config.is_cjk:
            return self._wrap_cjk_text(text)
        else:
            return self._wrap_western_text(text)

    def _wrap_western_text(self, text: str) -> str:
        """Quebra de linha para Inglês e Coreano baseada em palavras."""
        words = text.split()
        if not words:
            return ""

        total_chars = len(text)
        if total_chars <= self.config.max_cpl:
            return text

        # Tentar balancear em 2 linhas
        half_len = total_chars // 2
        best_split = len(words) // 2
        min_diff = 999999

        curr_len = 0
        for i, w in enumerate(words[:-1]):
            curr_len += len(w) + 1
            diff = abs(curr_len - half_len)
            # Priorizar quebra após pontuação
            if w.endswith((".", ",", "!", "?", ";", ":")):
                diff -= 8
            if diff < min_diff:
                min_diff = diff
                best_split = i + 1

        line1 = " ".join(words[:best_split])
        line2 = " ".join(words[best_split:])
        return f"{line1}\n{line2}"

    def _wrap_cjk_text(self, text: str) -> str:
        """Quebra de linha inteligente para Japonês e Chinês respeitando pontuação e morfemas MeCab."""
        clean_text = re.sub(r"\s+", "", text)
        if len(clean_text) <= self.config.max_cpl:
            return clean_text

        mid_point = len(clean_text) // 2
        best_idx = mid_point
        min_distance = 999999
        found_punct = False
        soft_limit = self.config.max_cpl + 3  # Margem suave evita cortar palavra quando linha passa 1–3 chars

        # 1. Tentar encontrar pontuação explícita (full-width e ASCII ?/!) sem deixar pontuação órfã na linha 2
        punct_chars = ("。", "、", "，", "！", "？", "?", "!", "…", "・", "—")
        for i, char in enumerate(clean_text[:-1]):
            if char in punct_chars:
                split_at = i + 1
                if clean_text[split_at] in self._JA_NO_LINE_START:
                    continue
                if split_at <= soft_limit and (len(clean_text) - split_at) <= soft_limit:
                    dist = abs(split_at - mid_point)
                    if dist < min_distance:
                        min_distance = dist
                        best_idx = split_at
                        found_punct = True

        if found_punct:
            return f"{clean_text[:best_idx]}\n{clean_text[best_idx:]}"

        # 2. Análise Morfológica (exclusiva para Japonês): quebrar exclusivamente em limites reais de morfemas
        if self.config.code == "ja":
            try:
                from japanese.morphology import JapaneseMorphologyAnalyzer
                tokens = JapaneseMorphologyAnalyzer.analyze(clean_text)
                if tokens and len(tokens) > 1:
                    curr_len = 0
                    best_morph_split = -1
                    min_morph_dist = 999999

                    for i, tok in enumerate(tokens[:-1]):
                        curr_len += len(tok.surface)
                        nxt_surface = tokens[i + 1].surface
                        if nxt_surface and nxt_surface[0] in self._JA_NO_LINE_START:
                            continue
                        if curr_len <= soft_limit and (len(clean_text) - curr_len) <= soft_limit:
                            dist = abs(curr_len - mid_point)
                            # Bonificar quebras após partículas (助詞) ou finais de predicado
                            if tok.is_particle:
                                dist -= 3
                            elif tok.surface in ("です", "ます", "けど", "から", "ので", "ね", "よ", "な"):
                                dist -= 2
                            if dist < min_morph_dist:
                                min_morph_dist = dist
                                best_morph_split = curr_len

                    # Se nenhum corte coube no soft_limit, ainda assim preferir o limite morfológico mais próximo do meio
                    # em vez de fatiar o meio de uma palavra!
                    if best_morph_split <= 0:
                        curr_len = 0
                        for i, tok in enumerate(tokens[:-1]):
                            curr_len += len(tok.surface)
                            nxt_surface = tokens[i + 1].surface
                            if nxt_surface and nxt_surface[0] in self._JA_NO_LINE_START:
                                continue
                            dist = abs(curr_len - mid_point)
                            if dist < min_morph_dist:
                                min_morph_dist = dist
                                best_morph_split = curr_len

                    if best_morph_split > 0:
                        return f"{clean_text[:best_morph_split]}\n{clean_text[best_morph_split:]}"
            except Exception:
                pass

        # 3. Fallback geométrico garantindo que linha 2 não comece com pontuação órfã
        split_idx = min(self.config.max_cpl, max(1, mid_point))
        while split_idx < len(clean_text) - 1 and clean_text[split_idx] in self._JA_NO_LINE_START:
            split_idx += 1
        return f"{clean_text[:split_idx]}\n{clean_text[split_idx:]}"

    def _stitch_short_blocks(self, blocks: list[SubtitleBlock]) -> list[SubtitleBlock]:
        """
        Mescla micro-fragmentos órfãos (ex: durações < min_duration_sec e poucos caracteres)
        com o bloco adjacente caso o intervalo acústico entre eles seja pequeno (<= 0.5s),
        evitando legendas piscantes ou fragmentadas (Padrão Netflix / VoiceStudio).
        """
        if len(blocks) <= 1:
            return blocks

        stitched: list[SubtitleBlock] = []
        skip_next = False

        for i in range(len(blocks)):
            if skip_next:
                skip_next = False
                continue

            curr = blocks[i]
            dur = curr.end - curr.start
            text_clean = curr.text.replace("\n", "").strip()

            char_threshold = 4 if self.config.is_cjk else 6
            ends_with_major_punct = any(text_clean.endswith(p) for p in self.config.punctuation_marks)
            is_orphan = (dur < self.config.min_duration_sec and len(text_clean) <= char_threshold and not ends_with_major_punct)

            merged = False
            if is_orphan:
                # Tentar mesclar com o bloco anterior se houver proximidade acústica
                if stitched and (curr.start - stitched[-1].end) <= 0.5:
                    prev = stitched[-1]
                    comb_text = f"{prev.text}{curr.text}" if self.config.is_cjk else f"{prev.text} {curr.text}"
                    formatted = self._format_lines(comb_text)
                    lines = [l for l in formatted.split("\n") if l.strip()]
                    if len(lines) <= self.config.max_lines and all(len(l) <= self.config.max_cpl for l in lines):
                        stitched[-1] = SubtitleBlock(
                            index=prev.index,
                            start=prev.start,
                            end=curr.end,
                            text=formatted
                        )
                        merged = True

                # Se não mesclou com o anterior, tentar mesclar com o próximo
                if not merged and i + 1 < len(blocks) and (blocks[i + 1].start - curr.end) <= 0.5:
                    nxt = blocks[i + 1]
                    comb_text = f"{curr.text}{nxt.text}" if self.config.is_cjk else f"{curr.text} {nxt.text}"
                    formatted = self._format_lines(comb_text)
                    lines = [l for l in formatted.split("\n") if l.strip()]
                    if len(lines) <= self.config.max_lines and all(len(l) <= self.config.max_cpl for l in lines):
                        stitched.append(SubtitleBlock(
                            index=curr.index,
                            start=curr.start,
                            end=nxt.end,
                            text=formatted
                        ))
                        skip_next = True
                        merged = True

            if not merged:
                stitched.append(curr)

        # Reindexar
        for idx, b in enumerate(stitched, start=1):
            b.index = idx

        return stitched

    def _post_process_timing(self, blocks: list[SubtitleBlock]) -> list[SubtitleBlock]:
        """Ajusta sobreposições, durações e gaps mínimos via TimingFixer (inspirado no Subtitle Edit)."""
        return TimingFixer.fix_timings(
            blocks,
            min_gap_sec=0.040,
            min_duration_sec=self.config.min_duration_sec,
            max_duration_sec=self.config.max_duration_sec,
        )
