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

        # 1. Pré-filtrar segmentos vazios ou ruídos puros
        valid_segments = [s for s in segments if s.text and s.text.strip()]
        if not valid_segments:
            return []

        raw_blocks: list[SubtitleBlock] = []
        block_idx = 1

        for seg in valid_segments:
            text = seg.text.strip()
            
            # Se o segmento tiver palavras detalhadas e for longo, podemos quebrá-lo em sub-blocos
            if seg.words and len(seg.words) > 1:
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
            else:
                formatted_text = self._format_lines(text)
                if formatted_text:
                    # Usar word timestamp se disponível, senão timestamp do segmento
                    start_t = seg.words[0].start if seg.words else seg.start
                    end_t = seg.words[-1].end if seg.words else seg.end
                    raw_blocks.append(SubtitleBlock(
                        index=block_idx,
                        start=start_t,
                        end=end_t,
                        text=formatted_text
                    ))
                    block_idx += 1

        # 2. Pós-processamento: ajustar sobreposições temporais e durações via TimingFixer
        return self._post_process_timing(raw_blocks)

    def _split_segment_by_words(self, seg: TranscriptionSegment) -> list[dict]:
        """Divide um segmento longo em unidades menores usando pontuação e pausas."""
        sub_blocks: list[dict] = []
        words = seg.words

        curr_words: list[WordTiming] = []
        curr_text_len = 0

        for i, w in enumerate(words):
            word_str = w.word
            curr_words.append(w)
            curr_text_len += len(word_str)

            # Verificar se há pontuação forte no final da palavra
            ends_with_major_punct = any(word_str.rstrip().endswith(p) for p in self.config.punctuation_marks)
            ends_with_sec_punct = any(word_str.rstrip().endswith(p) for p in self.config.secondary_punctuation)
            
            # Verificar pausa acústica com a próxima palavra
            has_acoustic_pause = False
            if i + 1 < len(words):
                next_word = words[i + 1]
                pause = next_word.start - w.end
                if pause >= 0.35:  # Pausa > 350ms
                    has_acoustic_pause = True

            # Decidir se deve fechar o bloco aqui
            should_break = False
            if ends_with_major_punct:
                should_break = True
            elif ends_with_sec_punct and curr_text_len >= self.config.max_cpl:
                should_break = True
            elif has_acoustic_pause and curr_text_len >= (self.config.max_cpl * 0.8):
                should_break = True
            elif curr_text_len >= (self.config.max_cpl * self.config.max_lines):
                should_break = True

            if should_break and curr_words:
                text_block = self._combine_words_text(curr_words)
                start_time = curr_words[0].start
                end_time = curr_words[-1].end

                sub_blocks.append({
                    "text": text_block,
                    "start": start_time,
                    "end": end_time
                })
                curr_words = []
                curr_text_len = 0

        # Palavras restantes
        if curr_words:
            text_block = self._combine_words_text(curr_words)
            start_time = curr_words[0].start
            end_time = curr_words[-1].end

            sub_blocks.append({
                "text": text_block,
                "start": start_time,
                "end": end_time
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
        """Quebra de linha inteligente para Japonês e Chinês respeitando unidades morfológicas."""
        # Limpar espaços em excesso no CJK
        clean_text = re.sub(r"\s+", "", text)
        if len(clean_text) <= self.config.max_cpl:
            return clean_text

        mid_point = len(clean_text) // 2
        best_idx = mid_point
        min_distance = 999999
        found_punct = False

        # 1. Tentar encontrar pontuação explícita perto do meio
        for i, char in enumerate(clean_text):
            if char in ("。", "、", "，", "！", "？", "…", "・", "—"):
                split_at = i + 1
                dist = abs(split_at - mid_point)
                if dist < min_distance and split_at < len(clean_text):
                    min_distance = dist
                    best_idx = split_at
                    found_punct = True

        if found_punct:
            line1 = clean_text[:best_idx]
            line2 = clean_text[best_idx:]
            return f"{line1}\n{line2}"

        # 2. Análise Morfológica (exclusiva para Japonês): quebrar após partículas ou limites de morfemas
        if self.config.code == "ja":
            try:
                from japanese.morphology import JapaneseMorphologyAnalyzer
                tokens = JapaneseMorphologyAnalyzer.analyze(clean_text)
                if tokens and len(tokens) > 1:
                    curr_len = 0
                    best_morph_split = mid_point
                    min_morph_dist = 999999

                    for i, tok in enumerate(tokens[:-1]):
                        curr_len += len(tok.surface)
                        dist = abs(curr_len - mid_point)
                        # Bonificar quebras que ocorrem após partículas (助詞) ou conjunções
                        if tok.is_particle:
                            dist -= 3
                        if dist < min_morph_dist and curr_len < len(clean_text):
                            min_morph_dist = dist
                            best_morph_split = curr_len

                    if best_morph_split > 0 and best_morph_split < len(clean_text):
                        line1 = clean_text[:best_morph_split]
                        line2 = clean_text[best_morph_split:]
                        return f"{line1}\n{line2}"
            except Exception:
                pass

        # 3. Fallback de corte geométrico
        line1 = clean_text[:best_idx]
        line2 = clean_text[best_idx:]
        return f"{line1}\n{line2}"

    def _post_process_timing(self, blocks: list[SubtitleBlock]) -> list[SubtitleBlock]:
        """Ajusta sobreposições, durações e gaps mínimos via TimingFixer (inspirado no Subtitle Edit)."""
        return TimingFixer.fix_timings(
            blocks,
            min_gap_sec=0.040,
            min_duration_sec=self.config.min_duration_sec,
            max_duration_sec=self.config.max_duration_sec,
        )
