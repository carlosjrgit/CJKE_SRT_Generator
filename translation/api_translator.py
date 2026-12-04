"""
Tradutor SRT blindado via API (OpenAI-compatible: OpenRouter, DeepSeek, OpenAI; e Google Gemini REST).
Traduz em lotes numerados com JSON estrito, janela de contexto do próprio vídeo e
validação programática anti-alucinação por linha (bloqueia roteiros inventados, vazamento de
coreano/chinês/japonês, respostas meta do LLM e estouro de linhas/caracteres).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
import json
import logging
import re
import time
import httpx

from core.config import TRANSLATION_PROVIDERS
from core.errors import GeradorSRTError
from subtitles.models import SubtitleBlock, parse_srt_timestamp

logger = logging.getLogger(__name__)


@dataclass
class TranslationConfig:
    """Configuração da API de tradução SRT."""
    provider: str = "gemini"           # "gemini", "vertex_ai", "openrouter", "deepseek", "openai"
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    source_lang: str = "ja"
    target_lang: str = "pt-BR"
    batch_size: int = 45
    context_window: int = 5
    inter_batch_delay_sec: float = 2.0  # Pausa suave entre lotes para respeitar RPM do Free Tier
    timeout_sec: float = 60.0

    def resolve_endpoint(self) -> tuple[str, str]:
        """Retorna (base_url, model) resolvendo defaults do provedor quando omitidos."""
        preset = TRANSLATION_PROVIDERS.get(self.provider.lower(), TRANSLATION_PROVIDERS["gemini"])
        url = (self.base_url or preset["base_url"]).rstrip("/")
        model = self.model or preset["default_model"]
        return url, model


class _SafetyBlockedBatch(Exception):
    """Exceção interna disparada quando o Gemini bloqueia um lote por filtro SAFETY."""
    pass


class TranslationGuard:
    """
    Validador programático pós-tradução que bloqueia todas as classes de alucinação
    observadas em tradutores LLM comuns antes que cheguem ao arquivo .srt final.
    """

    # Padrões de alucinação de roteiro, rubricas ou timestamps inventados
    _SCRIPT_HALLUCINATION_RE = re.compile(
        r"(?:\((?:Man|Woman|The man|The woman|Ele|Ela|Scene|Cena|voz masculina|voz feminina|He |She )\b"
        r"|\*\*\s*(?:CENA|HOMEM|MULHER|Homem|Mulher)\b"
        r"|\[\d{2}:\d{2}:\d{2}\])",
        re.IGNORECASE,
    )

    # Padrões de vazamento de resposta meta / recusa / chat do LLM
    _META_LEAK_RE = re.compile(
        r"(?:The translation of this line|cannot be translated|nonsensical nature"
        r"|Como você quer que eu traduza|não é possível traduzir|As an AI"
        r"|Acho que foi o que (?:ela|ele) disse|traduzindo para você)",
        re.IGNORECASE,
    )

    # Caracteres CJK / Hangul residuais quando o destino é idioma latino (pt-BR, en, es)
    _CJK_HANGUL_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")

    # Preposições/artigos curtos que ficam desajeitados sozinhos no fim da linha 1
    _ORPHAN_LINE_END_WORDS = {
        "a", "o", "as", "os", "e", "ou", "de", "da", "do", "das", "dos",
        "em", "no", "na", "nos", "nas", "um", "uma", "com", "por", "pra",
        "para", "que", "se", "ao", "à", "às", "aos",
        "the", "of", "to", "in", "on", "at", "and", "or", "an",
    }

    @classmethod
    def wrap_subtitle_lines(
        cls,
        text: str,
        max_cpl: int = 42,
        target_lang: str = "pt-BR",
    ) -> str:
        """
        Aplica quebra balanceada em até 2 linhas (~42 CPL, estilo Netflix/Subtitle Edit)
        para legendas traduzidas em idiomas de alfabeto latino, preferindo cortes em
        pontuação/cláusulas e evitando preposições órfãs no fim da 1ª linha.
        """
        if not text or not text.strip():
            return text
        if not target_lang.lower().startswith(("pt", "en", "es", "fr", "it", "de")):
            return text.strip()

        existing_lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(existing_lines) == 2 and all(len(l) <= max_cpl + 3 for l in existing_lines):
            return "\n".join(existing_lines)

        flat = re.sub(r"\s+", " ", " ".join(existing_lines)).strip()
        if len(flat) <= max_cpl:
            return flat

        words = flat.split(" ")
        if len(words) < 2:
            return flat

        best_pair: tuple[str, str] | None = None
        best_score = float("inf")

        for k in range(1, len(words)):
            l1 = " ".join(words[:k])
            l2 = " ".join(words[k:])
            len1, len2 = len(l1), len(l2)

            score = float(abs(len1 - len2))
            if len1 > max_cpl:
                score += 35.0 + (len1 - max_cpl) * 4.0
            if len2 > max_cpl:
                score += 35.0 + (len2 - max_cpl) * 4.0

            # Preferir quebras naturais após pontuação de cláusula/frase
            if l1[-1] in ",.;:!?—…":
                score -= 12.0

            # Evitar encerrar a primeira linha com artigo/preposição solta
            last_word_clean = re.sub(r"[^\wÀ-ÿ]", "", words[k - 1]).lower()
            if last_word_clean in cls._ORPHAN_LINE_END_WORDS:
                score += 10.0

            if score < best_score:
                best_score = score
                best_pair = (l1, l2)

        if best_pair:
            return f"{best_pair[0]}\n{best_pair[1]}"
        return flat

    @classmethod
    def sanitize(cls, text: str) -> str:
        """Limpa artefatos leves de Markdown e aspas japonesas sem alterar o sentido."""
        cleaned = text.strip()
        cleaned = cleaned.replace("**", "")
        cleaned = cleaned.replace("「", "").replace("」", "")
        # Remover espaços extras por linha preservando até 2 linhas
        lines = [l.strip() for l in cleaned.splitlines() if l.strip()]
        return "\n".join(lines)

    @classmethod
    def validate_line(
        cls,
        source_text: str,
        translated_text: str,
        target_lang: str = "pt-BR",
    ) -> tuple[bool, str | None]:
        """
        Valida uma única linha traduzida contra o original.
        Retorna (is_valid, reason_if_invalid).
        """
        if not translated_text or not translated_text.strip():
            return False, "Tradução vazia"

        txt = translated_text.strip()
        lines = [l for l in txt.splitlines() if l.strip()]

        # 1. Máximo de 2 linhas por bloco SRT (bloqueia roteiros de 10–20 linhas!)
        if len(lines) > 2:
            return False, f"Excesso de linhas ({len(lines)} > 2)"

        # 2. Bloquear alucinação de roteiro / falantes inventados / timestamps falsos
        if cls._SCRIPT_HALLUCINATION_RE.search(txt):
            return False, "Alucinação de formato de roteiro/rubrica detectada"

        # 3. Bloquear meta-comentários ou recusas do LLM
        if cls._META_LEAK_RE.search(txt):
            return False, "Vazamento de resposta meta/recusa do LLM"

        # 4. Bloquear vazamento de Japonês/Chinês/Coreano em traduções para idioma latino
        if target_lang.lower().startswith(("pt", "en", "es", "fr", "it", "de")):
            if cls._CJK_HANGUL_RE.search(txt):
                return False, "Vazamento de caracteres CJK/Coreano na tradução"

        # 5. Bloquear expansão desproporcional (ex: 'うん' virando parágrafo de 200 caracteres)
        src_len = max(1, len(source_text.replace("\n", "").strip()))
        max_allowed_len = max(95, src_len * 7)
        flat_len = len(txt.replace("\n", ""))
        if flat_len > max_allowed_len:
            return False, f"Expansão desproporcional ({flat_len} chars para original de {src_len} chars)"

        return True, None


class SRTApiTranslator:
    """
    Traduz blocos de SubtitleBlock em lotes estruturados (JSON) com validação e retry cirúrgico.
    """

    SYSTEM_PROMPT = """Você é um tradutor profissional de legendas (.srt) especializado em japonês coloquial, dialetos (incluindo Kansai-ben) e diálogos adultos/íntimos para Português do Brasil (pt-BR).

REGRAS ESTRITAS:
1. Traduza CADA item numerado do objeto JSON "items" de forma natural, direta e fiel ao registro original (casual, íntimo, coloquial ou explícito — NUNCA censure, suavize ou omita termos).
2. Preserve ambiguidade pragmática (ex: ダメ, やめて, 待って, いや, 恥ずかしい, 許して) de acordo com o contexto real das falas anteriores fornecidas em "context".
3. NUNCA invente falas, cenas, rubricas, nomes de personagens ou descrições como "(Man)", "(Woman)", "(Ele)", "(Cena: ...)", "**CENA 1**", "[00:00:00]".
4. NUNCA inclua comentários meta, explicações, avisos ou perguntas.
5. NUNCA deixe palavras em japonês, chinês ou coreano na tradução.
6. Cada tradução deve ter no máximo 2 linhas curtas próprias para legenda SRT (nunca um parágrafo longo).
7. Os IDs listados em "turn_breaks_after_long_pause_ids" iniciam após pausa longa (>= 1,5s) ou provável troca de falante/cena: encerre a fala do bloco imediatamente anterior com pontuação final adequada (NUNCA com vírgula pendente ligando falas separadas) e inicie o bloco listado com letra maiúscula.
8. Responda ESTRITAMENTE em JSON válido no formato:
{"translations": {"<id>": "<tradução fiel>", ...}}
com EXATAMENTE as mesmas chaves de "items"."""

    # Configurações de segurança para Gemini API (evita bloqueio falso de legendas adultas/coloquiais)
    GEMINI_SAFETY_SETTINGS = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    ]

    def __init__(self, config: TranslationConfig):
        self.config = config

    @staticmethod
    def load_srt_blocks(srt_path: str | Path) -> list[SubtitleBlock]:
        """Lê um arquivo .srt existente (UTF-8 / UTF-8-BOM) para lista de SubtitleBlock."""
        path = Path(srt_path).resolve()
        content = path.read_text(encoding="utf-8-sig", errors="replace")
        blocks: list[SubtitleBlock] = []
        ts_re = re.compile(r"(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})")

        for raw_block in re.split(r"\r?\n\r?\n+", content.strip()):
            lines = [l for l in raw_block.splitlines()]
            if len(lines) < 2:
                continue
            m = ts_re.search(lines[1])
            if not m:
                continue
            try:
                idx = int(lines[0].strip())
            except ValueError:
                idx = len(blocks) + 1
            start_s = parse_srt_timestamp(m.group(1))
            end_s = parse_srt_timestamp(m.group(2))
            body = "\n".join(lines[2:]).strip()
            if body:
                blocks.append(SubtitleBlock(index=idx, start=start_s, end=end_s, text=body))
        return blocks

    @staticmethod
    def build_output_path(srt_path: str | Path, target_lang: str = "pt-BR") -> Path:
        """
        Gera o caminho do arquivo traduzido preservando SEMPRE o arquivo original intacto.
        Ex: exemplo.srt -> exemplo.pt-BR.srt
        """
        src = Path(srt_path).resolve()
        candidate = src.with_name(f"{src.stem}.{target_lang}.srt")
        if candidate == src:
            candidate = src.with_name(f"{src.stem}_traduzido.{target_lang}.srt")
        return candidate

    @staticmethod
    def _load_translation_checkpoint(checkpoint_path: Path | None) -> dict[int, str]:
        """Carrega blocos já traduzidos de um checkpoint JSONL retomável."""
        restored: dict[int, str] = {}
        if not checkpoint_path or not checkpoint_path.is_file():
            return restored
        try:
            for raw in checkpoint_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    idx = int(rec["index"])
                    txt = str(rec["text"])
                    restored[idx] = txt
                except Exception:
                    continue
        except Exception as e:
            logger.warning(f"[TRADUTOR CHECKPOINT] Falha ao ler checkpoint {checkpoint_path}: {e}")
        return restored

    @staticmethod
    def _append_translation_checkpoint(
        checkpoint_path: Path | None,
        entries: Sequence[tuple[int, str]],
    ) -> None:
        """Persiste incrementalmente um lote traduzido no checkpoint JSONL."""
        if not checkpoint_path or not entries:
            return
        try:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint_path, "a", encoding="utf-8") as f:
                for idx, txt in entries:
                    f.write(json.dumps({"index": idx, "text": txt}, ensure_ascii=False) + "\n")
                f.flush()
        except Exception as e:
            logger.warning(f"[TRADUTOR CHECKPOINT] Falha ao gravar checkpoint: {e}")

    def translate_blocks(
        self,
        blocks: Sequence[SubtitleBlock],
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> tuple[list[SubtitleBlock], dict]:
        """
        Traduz todos os blocos em lotes validados com:
        - Checkpoint retomável por lote (JSONL) para vídeos longos (ex: 4h+);
        - Pausa suave entre lotes (anti-429 RPM);
        - Bisseção inteligente em bloqueios SAFETY do Gemini (economiza cota).
        """
        if not blocks:
            return [], {"total": 0, "translated": 0, "retried": 0, "fallbacks": 0, "resumed": 0, "safety_splits": 0}

        if not self.config.api_key or not self.config.api_key.strip():
            raise ValueError("Chave de API de tradução não configurada.")

        chk_file = Path(checkpoint_path) if checkpoint_path else None
        cached_map = self._load_translation_checkpoint(chk_file)

        total = len(blocks)
        batch_size = max(1, int(self.config.batch_size))
        translated_by_idx: dict[int, str] = dict(cached_map)
        stats = {
            "total": total,
            "translated": 0,
            "retried": 0,
            "fallbacks": 0,
            "resumed": 0,
            "safety_splits": 0,
        }

        # Contabilizar blocos já restaurados do checkpoint
        pending_positions: list[int] = []
        for pos, blk in enumerate(blocks):
            if blk.index in translated_by_idx:
                stats["resumed"] += 1
                stats["translated"] += 1
            else:
                pending_positions.append(pos)

        if stats["resumed"] > 0:
            logger.info(
                f"[TRADUTOR CHECKPOINT] Retomando tradução: {stats['resumed']}/{total} blocos já concluídos."
            )
            if progress_callback:
                try:
                    progress_callback(stats["resumed"], total)
                except Exception:
                    pass

        done_count = stats["resumed"]
        batches_sent = 0

        for p_start in range(0, len(pending_positions), batch_size):
            if cancel_check and cancel_check():
                logger.info("Tradução cancelada pelo usuário. Checkpoint preservado.")
                break

            # Pausa preventiva suave entre lotes (evita disparar HTTP 429 RPM no Free Tier)
            if batches_sent > 0 and self.config.inter_batch_delay_sec > 0:
                delay_remaining = float(self.config.inter_batch_delay_sec)
                while delay_remaining > 0:
                    if cancel_check and cancel_check():
                        break
                    step = min(0.25, delay_remaining)
                    time.sleep(step)
                    delay_remaining -= step
                if cancel_check and cancel_check():
                    break

            pos_slice = pending_positions[p_start : p_start + batch_size]
            batch = [blocks[p] for p in pos_slice]
            first_pos = pos_slice[0]
            ctx_start = max(0, first_pos - self.config.context_window)
            context_slice = list(blocks[ctx_start:first_pos])

            batches_sent += 1
            batch_map, safety_blocked_ids = self._translate_batch_with_safety_split(
                batch, context_slice, stats=stats, cancel_check=cancel_check
            )

            batch_checkpoint_entries: list[tuple[int, str]] = []
            cancelled_now = False

            for blk in batch:
                key = str(blk.index)
                raw_tr = batch_map.get(key, "")
                sanitized = TranslationGuard.sanitize(raw_tr)
                is_ok, reason = TranslationGuard.validate_line(
                    blk.text, sanitized, target_lang=self.config.target_lang
                )

                if not is_ok:
                    if cancel_check and cancel_check():
                        cancelled_now = True
                        break
                    # Se o próprio bloco já foi isoladamente bloqueado por SAFETY, não queimar outro retry
                    if blk.index in safety_blocked_ids:
                        logger.warning(
                            f"[TRADUTOR SAFETY FALLBACK] Bloco #{blk.index} bloqueado pelo filtro SAFETY do servidor. "
                            f"Mantendo original limpo."
                        )
                        sanitized = blk.text
                        stats["fallbacks"] += 1
                    else:
                        logger.warning(
                            f"[TRADUTOR GUARD] Bloco #{blk.index} rejeitado ({reason}). Tentando retry isolado..."
                        )
                        stats["retried"] += 1
                        retry_tr = self._retry_single_block(blk, context_slice)
                        retry_sanitized = TranslationGuard.sanitize(retry_tr)
                        retry_ok, retry_reason = TranslationGuard.validate_line(
                            blk.text, retry_sanitized, target_lang=self.config.target_lang
                        )
                        if retry_ok:
                            sanitized = retry_sanitized
                            is_ok = True
                        else:
                            logger.warning(
                                f"[TRADUTOR FALLBACK] Retry do bloco #{blk.index} também rejeitado ({retry_reason}). "
                                f"Mantendo original limpo para evitar alucinação."
                            )
                            sanitized = blk.text
                            stats["fallbacks"] += 1

                if is_ok:
                    sanitized = TranslationGuard.wrap_subtitle_lines(
                        sanitized, max_cpl=42, target_lang=self.config.target_lang
                    )
                    stats["translated"] += 1

                translated_by_idx[blk.index] = sanitized
                batch_checkpoint_entries.append((blk.index, sanitized))
                done_count += 1

            # Salvar lote concluído imediatamente no checkpoint JSONL (mesmo se cancelado durante a resposta)
            if batch_checkpoint_entries:
                self._append_translation_checkpoint(chk_file, batch_checkpoint_entries)

            if progress_callback:
                try:
                    progress_callback(min(total, done_count), total)
                except Exception:
                    pass

            if cancelled_now or (cancel_check and cancel_check()):
                logger.info("Tradução cancelada pelo usuário. Checkpoint preservado.")
                break

        # Montar lista final preservando a ordem exata dos blocos originais
        translated_blocks = [
            SubtitleBlock(
                index=blk.index,
                start=blk.start,
                end=blk.end,
                text=translated_by_idx.get(blk.index, blk.text),
            )
            for blk in blocks
        ]
        return translated_blocks, stats

    def _translate_batch_with_safety_split(
        self,
        batch: Sequence[SubtitleBlock],
        context_blocks: Sequence[SubtitleBlock],
        stats: dict,
        cancel_check: Callable[[], bool] | None = None,
        min_split_size: int = 4,
    ) -> tuple[dict[str, str], set[int]]:
        """
        Envia o lote e, se o servidor bloquear por SAFETY, divide o lote ao meio (bisseção)
        em vez de desperdiçar retries individuais em todas as linhas do lote.
        Retorna (dicionario_traducoes, conjunto_ids_bloqueados_por_safety).
        """
        if not batch or (cancel_check and cancel_check()):
            return {}, set()

        try:
            result_map = self._translate_batch_request(batch, context_blocks)
            return result_map, set()
        except _SafetyBlockedBatch:
            if len(batch) <= min_split_size:
                logger.warning(
                    f"[TRADUTOR SAFETY] Sublote mínimo ({len(batch)} blocos) ainda bloqueado por SAFETY; "
                    f"acionando fallback seguro sem desperdiçar cota."
                )
                return {}, {b.index for b in batch}

            mid = len(batch) // 2
            left_batch = list(batch[:mid])
            right_batch = list(batch[mid:])
            stats["safety_splits"] = stats.get("safety_splits", 0) + 1
            logger.info(
                f"[TRADUTOR SAFETY SPLIT] Lote de {len(batch)} bloqueado por SAFETY — "
                f"dividindo em {len(left_batch)} + {len(right_batch)} blocos."
            )

            left_map, left_blocked = self._translate_batch_with_safety_split(
                left_batch, context_blocks, stats=stats, cancel_check=cancel_check, min_split_size=min_split_size
            )
            right_ctx = list(left_batch[-self.config.context_window :])
            right_map, right_blocked = self._translate_batch_with_safety_split(
                right_batch, right_ctx, stats=stats, cancel_check=cancel_check, min_split_size=min_split_size
            )

            merged = {**left_map, **right_map}
            return merged, (left_blocked | right_blocked)

    def _translate_batch_request(
        self,
        batch: Sequence[SubtitleBlock],
        context_blocks: Sequence[SubtitleBlock],
    ) -> dict[str, str]:
        """Envia um lote de blocos para a API e decodifica o JSON de traduções."""
        # Identificar pausas longas (>= 1.5s) entre blocos para evitar vírgulas conectando falantes diferentes
        turn_breaks: list[str] = []
        for idx_in_batch, blk in enumerate(batch):
            prev_blk = batch[idx_in_batch - 1] if idx_in_batch > 0 else (context_blocks[-1] if context_blocks else None)
            if prev_blk is not None and (blk.start - prev_blk.end) >= 1.5:
                turn_breaks.append(str(blk.index))

        payload_obj: dict = {
            "source_language": self.config.source_lang,
            "target_language": self.config.target_lang,
            "context_previous_lines_do_not_translate": [b.text.replace("\n", " ") for b in context_blocks],
            "items": {str(b.index): b.text.replace("\n", " ") for b in batch},
        }
        if turn_breaks:
            payload_obj["turn_breaks_after_long_pause_ids"] = turn_breaks

        user_prompt = json.dumps(payload_obj, ensure_ascii=False)

        try:
            raw_resp = self._call_llm_json(self.SYSTEM_PROMPT, user_prompt)
            return self._extract_translations_dict(raw_resp)
        except (GeradorSRTError, _SafetyBlockedBatch):
            raise
        except Exception as e:
            logger.warning(f"[TRADUTOR API] Falha no lote ({len(batch)} blocos): {e}")
            return {}

    def _retry_single_block(
        self,
        blk: SubtitleBlock,
        context_blocks: Sequence[SubtitleBlock],
    ) -> str:
        """Retry cirúrgico de um único bloco rejeitado pelo TranslationGuard."""
        payload_obj = {
            "target_language": self.config.target_lang,
            "context_only": [b.text.replace("\n", " ") for b in context_blocks[-3:]],
            "items": {str(blk.index): blk.text.replace("\n", " ")},
            "note": "Traduza APENAS o item único acima em 1 frase curta em português, sem tags nem explicações.",
        }
        try:
            raw_resp = self._call_llm_json(self.SYSTEM_PROMPT, json.dumps(payload_obj, ensure_ascii=False))
            parsed = self._extract_translations_dict(raw_resp)
            return parsed.get(str(blk.index), "")
        except GeradorSRTError:
            raise
        except _SafetyBlockedBatch:
            return ""
        except Exception as e:
            logger.debug(f"[TRADUTOR API] Falha no retry isolado #{blk.index}: {e}")
            return ""

    def _call_llm_json(self, system_prompt: str, user_prompt: str) -> str:
        """Executa chamada HTTP REST (Gemini AI Studio, Vertex AI ou OpenAI-compatible) com fail-fast e backoff 429."""
        api_key = self.config.api_key.strip()
        provider = self.config.provider.lower()

        # Auto-detecção segura pelo prefixo da chave Google:
        # Tanto 'AQ.' (formato atual do Google AI Studio) quanto 'AIza' (legado) funcionam
        # no endpoint gratuito do AI Studio (generativelanguage.googleapis.com).
        # Só respeita 'vertex_ai' se o usuário tiver escolhido Vertex AI explicitamente.
        if (api_key.startswith("AQ.") or api_key.startswith("AIza")) and provider not in ("gemini", "vertex_ai") and not self.config.base_url:
            logger.info("[TRADUTOR API] Chave Google Gemini detectada — usando Google Gemini API (AI Studio).")
            provider = "gemini"
            self.config.provider = "gemini"
            if "/" in (self.config.model or ""):
                self.config.model = self.config.model.split("/")[-1]

        base_url, model = self.config.resolve_endpoint()

        # Backoff automático para HTTP 429 (cota RPM do Free Tier) + suporte a Retry-After
        backoff_delays = (6.0, 15.0, 35.0, 60.0)
        with httpx.Client(timeout=self.config.timeout_sec) as client:
            for attempt in range(len(backoff_delays) + 1):
                if provider in ("gemini", "vertex_ai"):
                    url = f"{base_url}/models/{model}:generateContent"
                    headers = {
                        "Content-Type": "application/json",
                        "x-goog-api-key": api_key,
                    }
                    body = {
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "safetySettings": self.GEMINI_SAFETY_SETTINGS,
                        "generationConfig": {
                            "temperature": 0.2,
                            "responseMimeType": "application/json",
                        },
                    }
                else:
                    url = f"{base_url}/chat/completions"
                    headers = {
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    }
                    body = {
                        "model": model,
                        "temperature": 0.2,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    }

                resp = client.post(url, headers=headers, json=body)

                if getattr(resp, "status_code", 200) == 429:
                    if attempt < len(backoff_delays):
                        retry_after = None
                        try:
                            ra_hdr = resp.headers.get("retry-after")
                            if ra_hdr:
                                retry_after = float(ra_hdr)
                        except Exception:
                            pass
                        wait_s = max(backoff_delays[attempt], retry_after or 0.0)
                        logger.warning(f"[TRADUTOR API] Rate limit (HTTP 429). Aguardando {wait_s:.0f}s antes de continuar...")
                        time.sleep(wait_s)
                        continue
                    detail = ""
                    try:
                        detail = resp.text[:400]
                    except Exception:
                        pass
                    raise GeradorSRTError(
                        "Limite de cota da API atingido (HTTP 429 — RPM/RPD).\n"
                        "Seu progresso até o último lote foi salvo no checkpoint — aguarde a renovação da cota e clique novamente para retomar de onde parou.",
                        details=detail,
                    )

                self._check_fatal_http_error(resp, provider, model)
                resp.raise_for_status()
                data = resp.json()

                if provider in ("gemini", "vertex_ai"):
                    block_reason = data.get("promptFeedback", {}).get("blockReason")
                    if block_reason:
                        logger.warning(f"[GEMINI API] Lote bloqueado pelo filtro de entrada ({block_reason}).")
                        raise _SafetyBlockedBatch(f"promptFeedback.blockReason={block_reason}")
                    candidates = data.get("candidates", [])
                    if not candidates:
                        return "{}"
                    finish_reason = candidates[0].get("finishReason", "")
                    if finish_reason == "SAFETY":
                        logger.warning("[GEMINI API] Resposta bloqueada por finishReason=SAFETY.")
                        raise _SafetyBlockedBatch("finishReason=SAFETY")
                    parts = candidates[0].get("content", {}).get("parts", [])
                    return "".join(p.get("text", "") for p in parts)
                else:
                    choices = data.get("choices", [])
                    if not choices:
                        return "{}"
                    return choices[0].get("message", {}).get("content", "{}")

        return "{}"

    @staticmethod
    def _check_fatal_http_error(resp: httpx.Response, provider: str, model: str) -> None:
        """Aborta imediatamente em erros de autenticação/configuração (400/401/403/404) sem desperdiçar retries."""
        status = getattr(resp, "status_code", 200)
        if not isinstance(status, int):
            return
        if status in (400, 401, 403, 404):
            detail = ""
            try:
                detail = resp.text[:400]
            except Exception:
                pass
            if status in (401, 403):
                raise GeradorSRTError(
                    f"Falha de autenticação na API ({provider} — HTTP {status}).\n"
                    f"Verifique se a API Key corresponde ao provedor selecionado.",
                    details=detail,
                )
            if status == 404:
                raise GeradorSRTError(
                    f"Modelo '{model}' não encontrado no provedor '{provider}' (HTTP 404).",
                    details=detail,
                )
            raise GeradorSRTError(
                f"Requisição rejeitada pela API ({provider} / {model} — HTTP 400).",
                details=detail,
            )

    @staticmethod
    def _extract_translations_dict(raw_json_str: str) -> dict[str, str]:
        """Extrai com tolerância segura o dicionário {id: texto} da resposta JSON."""
        if not raw_json_str:
            return {}
        try:
            match = re.search(r"\{.*\}", raw_json_str, re.DOTALL)
            if not match:
                return {}
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                inner = data.get("translations", data)
                if isinstance(inner, dict):
                    return {str(k): str(v) for k, v in inner.items() if v is not None}
        except Exception as e:
            logger.debug(f"[TRADUTOR API] JSON inválido retornado pelo modelo: {e}")
        return {}
