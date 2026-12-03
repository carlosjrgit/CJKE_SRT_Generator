"""
Tradutor SRT blindado via API (OpenAI-compatible: OpenRouter, DeepSeek, OpenAI; e Google Gemini REST).
Traduz em lotes numerados com JSON estrito, janela de contexto do próprio vídeo e
validação programática anti-alucinação por linha (bloqueia roteiros inventados, vazamento de
coreano/chinês/japonês, respostas meta do LLM e estouro de linhas/caracteres).
"""

from dataclasses import dataclass
from typing import Callable, Sequence
import json
import logging
import re
import httpx

from core.config import TRANSLATION_PROVIDERS
from subtitles.models import SubtitleBlock

logger = logging.getLogger(__name__)


@dataclass
class TranslationConfig:
    """Configuração da API de tradução SRT."""
    provider: str = "openrouter"       # "openrouter", "deepseek", "gemini", "openai"
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    source_lang: str = "ja"
    target_lang: str = "pt-BR"
    batch_size: int = 25
    context_window: int = 5
    timeout_sec: float = 45.0

    def resolve_endpoint(self) -> tuple[str, str]:
        """Retorna (base_url, model) resolvendo defaults do provedor quando omitidos."""
        preset = TRANSLATION_PROVIDERS.get(self.provider.lower(), TRANSLATION_PROVIDERS["openrouter"])
        url = (self.base_url or preset["base_url"]).rstrip("/")
        model = self.model or preset["default_model"]
        return url, model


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
7. Responda ESTRITAMENTE em JSON válido no formato:
{"translations": {"<id>": "<tradução fiel>", ...}}
com EXATAMENTE as mesmas chaves de "items"."""

    def __init__(self, config: TranslationConfig):
        self.config = config

    def translate_blocks(
        self,
        blocks: Sequence[SubtitleBlock],
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[list[SubtitleBlock], dict]:
        """
        Traduz todos os blocos em lotes validados.
        Retorna (blocos_traduzidos, estatisticas).
        """
        if not blocks:
            return [], {"total": 0, "translated": 0, "retried": 0, "fallbacks": 0}

        if not self.config.api_key or not self.config.api_key.strip():
            raise ValueError("Chave de API de tradução não configurada.")

        total = len(blocks)
        batch_size = max(1, int(self.config.batch_size))
        translated_blocks: list[SubtitleBlock] = []
        stats = {"total": total, "translated": 0, "retried": 0, "fallbacks": 0}

        for start_idx in range(0, total, batch_size):
            if cancel_check and cancel_check():
                logger.info("Tradução cancelada pelo usuário.")
                break

            batch = list(blocks[start_idx : start_idx + batch_size])
            ctx_start = max(0, start_idx - self.config.context_window)
            context_slice = list(blocks[ctx_start:start_idx])

            batch_map = self._translate_batch_request(batch, context_slice)

            for blk in batch:
                if cancel_check and cancel_check():
                    break

                key = str(blk.index)
                raw_tr = batch_map.get(key, "")
                sanitized = TranslationGuard.sanitize(raw_tr)
                is_ok, reason = TranslationGuard.validate_line(
                    blk.text, sanitized, target_lang=self.config.target_lang
                )

                if not is_ok:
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
                    stats["translated"] += 1

                translated_blocks.append(SubtitleBlock(
                    index=blk.index,
                    start=blk.start,
                    end=blk.end,
                    text=sanitized,
                ))

            if progress_callback:
                try:
                    progress_callback(min(total, start_idx + len(batch)), total)
                except Exception:
                    pass

        return translated_blocks, stats

    def _translate_batch_request(
        self,
        batch: Sequence[SubtitleBlock],
        context_blocks: Sequence[SubtitleBlock],
    ) -> dict[str, str]:
        """Envia um lote de blocos para a API e decodifica o JSON de traduções."""
        payload_obj = {
            "source_language": self.config.source_lang,
            "target_language": self.config.target_lang,
            "context_previous_lines_do_not_translate": [b.text.replace("\n", " ") for b in context_blocks],
            "items": {str(b.index): b.text.replace("\n", " ") for b in batch},
        }
        user_prompt = json.dumps(payload_obj, ensure_ascii=False)

        try:
            raw_resp = self._call_llm_json(self.SYSTEM_PROMPT, user_prompt)
            return self._extract_translations_dict(raw_resp)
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
        except Exception as e:
            logger.debug(f"[TRADUTOR API] Falha no retry isolado #{blk.index}: {e}")
            return ""

    def _call_llm_json(self, system_prompt: str, user_prompt: str) -> str:
        """Executa chamada HTTP REST (Gemini nativo ou OpenAI-compatible)."""
        base_url, model = self.config.resolve_endpoint()
        provider = self.config.provider.lower()

        with httpx.Client(timeout=self.config.timeout_sec) as client:
            if provider == "gemini":
                url = f"{base_url}/models/{model}:generateContent"
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": self.config.api_key.strip(),
                }
                body = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "temperature": 0.2,
                        "responseMimeType": "application/json",
                    },
                }
                resp = client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    return "{}"
                parts = candidates[0].get("content", {}).get("parts", [])
                return "".join(p.get("text", "") for p in parts)
            else:
                url = f"{base_url}/chat/completions"
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.config.api_key.strip()}",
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
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices", [])
                if not choices:
                    return "{}"
                return choices[0].get("message", {}).get("content", "{}")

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
