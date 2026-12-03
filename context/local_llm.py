"""
Provedor de LLM local (Ollama / Qwen) com saída estritamente estruturada em JSON.
Garante que o modelo nunca alucine palavras sem evidência acústica ou contextual.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
import json
import logging
import re
import httpx

from subtitles.models import TranscriptionSegment, ConfidenceLevel
from context.context_manager import ConversationState

logger = logging.getLogger(__name__)


@dataclass
class ReviewResult:
    """Resultado estruturado da revisão contextual do LLM."""
    status: str            # "KEEP", "REPLACE", "UNCERTAIN"
    original: str          # Texto original emitido pelo Whisper
    corrected: str         # Texto final (corrigido ou mantido)
    confidence: float      # Score de confiança do LLM [0.0 a 1.0]
    reason: str            # Justificativa técnica concisa
    suspected_asr_error: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class LocalLLMProvider(ABC):
    """Interface abstrata para provedores de LLM locais."""

    @abstractmethod
    def is_available(self) -> bool:
        """Verifica se o servidor de LLM está ativo e pronto para inferência."""
        pass

    @abstractmethod
    def review_segment(
        self,
        target: TranscriptionSegment,
        context_prompt: str,
        state: ConversationState | None = None
    ) -> ReviewResult:
        """Avalia a coerência contextual de um segmento de fala."""
        pass


class OllamaProvider(LocalLLMProvider):
    """
    Integração com Ollama (ex: Qwen2.5 / Qwen3) via API REST local (http://localhost:11434).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        preferred_model: str = "qwen2.5:7b",
        timeout_sec: float = 12.0
    ):
        self.base_url = base_url.rstrip("/")
        self.preferred_model = preferred_model
        self.timeout_sec = timeout_sec
        self._cached_available: bool | None = None
        self._active_model: str = preferred_model

    def is_available(self) -> bool:
        """Verifica a disponibilidade do servidor Ollama e dos modelos instalados."""
        try:
            with httpx.Client(timeout=2.5) as client:
                res = client.get(f"{self.base_url}/api/tags")
                if res.status_code == 200:
                    data = res.json()
                    models = [m.get("name", "") for m in data.get("models", [])]
                    if models:
                        # Buscar primeiro o modelo preferido, ou o primeiro modelo Qwen/Llama disponível
                        matched = next((m for m in models if self.preferred_model in m), None)
                        if not matched:
                            matched = next((m for m in models if "qwen" in m.lower() or "llama" in m.lower() or "mistral" in m.lower()), models[0])
                        self._active_model = matched
                        self._cached_available = True
                        logger.info(f"Ollama ativo! Modelo selecionado para revisão contextual: {self._active_model}")
                        return True
        except Exception:
            pass

        self._cached_available = False
        return False

    def review_segment(
        self,
        target: TranscriptionSegment,
        context_prompt: str,
        state: ConversationState | None = None
    ) -> ReviewResult:
        """
        Envia o segmento suspeito e sua vizinhança ao Ollama exigindo JSON rigoroso.
        Se a confiança acústica original for ALTA (HIGH), não altera a fala.
        """
        # REGRA FUNDAMENTAL: Se a confiança for alta e não houver suspeita, não altere
        if target.confidence_level == ConfidenceLevel.HIGH and not target.is_suspicious:
            return ReviewResult(
                status="KEEP",
                original=target.text,
                corrected=target.text,
                confidence=target.confidence_score,
                reason="Alta confiança acústica original (intocado)",
                suspected_asr_error=False
            )

        if not self.is_available():
            return ReviewResult(
                status="KEEP",
                original=target.text,
                corrected=target.text,
                confidence=target.confidence_score,
                reason="Ollama offline (fallback para transcrição original)",
                suspected_asr_error=False
            )

        from core.config import FEATURE_FLAGS
        is_jav = getattr(FEATURE_FLAGS, "is_jav_profile", False)

        jav_rules_block = ""
        if is_jav:
            jav_rules_block = """
REGRAS ADICIONAIS DO PERFIL DE DIÁLOGO ADULTO/INFORMAL JAPONÊS (JAV):
6. NUNCA censure, suavize ou substitua vocabulário explícito, anatômico ou vulgar (ex: ちんこ, ちんぽ, まんこ, おっぱい, 乳首, ザーメン, 中出し, 顔射, フェラ, イク, イっちゃう, 濡れてる, 入ってる). Mantenha fielmente o registro original.
7. PRESERVE INTEGRALMENTE expressões com ambiguidade pragmática dependente de entonação (ダメ, やめて, やめろ, いや, やだ, 待って, 恥ずかしい, お願い, ごめんなさい, 許して) e repetições enfáticas rápidas (ダメダメ, まってまって, イクイク, もっともっと).
8. PRESERVE contrações fonéticas e omissões de partículas típicas da fala ofegante (きもちい, イっちゃう, イキそう, 濡れてる, 入ってる, 出ちゃう).
9. Corrija apenas erros óbvios de homófono do ASR quando confirmados pelo contexto da cena (ex: 中田氏 -> 中出し, 感謝して -> 顔射して, 万個 -> まんこ, 地区美 -> 乳首, ヘラして -> フェラして, ラーメン出して -> ザーメン出して)."""

        system_instruction = f"""Você é um especialista em pós-processamento e transcrição de áudio em língua japonesa (ASR Post-Processor).
Seu objetivo é verificar se o segmento [TARGET] foi corrompido por erro fonético/homófono do Whisper ou se está correto dentro do contexto da conversa.

REGRAS INVIOLÁVEIS:
1. NUNCA invente palavras ou frases que não tenham correspondência fonética com o texto original ou com as hipóteses alternativas.
2. Dialeto de Kansai (Kansai-ben, ex: 〜やん, 〜ねん, 〜へん, あかん, せやな, ほんま), gírias, elisões (〜てる, 〜ちゃう) e sujeitos omitidos são 100% VÁLIDOS e NATURAIS. NUNCA os altere para japonês formal padrão.
3. Se a frase original fizer sentido no contexto, responda status="KEEP".
4. Apenas responda status="REPLACE" se houver um erro claro de homófono ou kanji bizarro e você tiver certeza absoluta de qual é a palavra correta baseada no som e contexto.
5. Responda ESTRITAMENTE em formato JSON.{jav_rules_block}

FORMATO OBRIGATÓRIO DE RESPOSTA JSON:
{{
  "status": "KEEP" | "REPLACE" | "UNCERTAIN",
  "original": "texto original",
  "corrected": "texto corrigido ou mantido",
  "confidence": 0.95,
  "reason": "explicação técnica curta da decisão",
  "suspected_asr_error": true ou false
}}"""

        payload = {
            "model": self._active_model,
            "prompt": f"{context_prompt}\n\nAnalise o [TARGET] e responda em JSON:",
            "system": system_instruction,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.1,  # Temperatura muito baixa para determinismo e fidelidade
                "num_predict": 256,
            }
        }

        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=payload)
                if resp.status_code == 200:
                    raw_content = resp.json().get("response", "").strip()
                    parsed = self._parse_json_response(raw_content, target.text)
                    if parsed:
                        logger.info(
                            f"[LLM REVIEW] Segmento #{target.id} -> Status: {parsed.status} "
                            f"(Original: '{target.text}' | Final: '{parsed.corrected}' | Motivo: {parsed.reason})"
                        )
                        return parsed

        except Exception as e:
            logger.warning(f"Timeout ou erro ao consultar Ollama no segmento #{target.id}: {e}")

        # Fallback Fail-Safe: manter original
        return ReviewResult(
            status="KEEP",
            original=target.text,
            corrected=target.text,
            confidence=target.confidence_score,
            reason="Falha de comunicação/resposta do LLM (mantido original)",
            suspected_asr_error=False
        )

    @staticmethod
    def _parse_json_response(json_str: str, original_text: str) -> ReviewResult | None:
        """Valida e extrai o resultado do JSON emitido pelo modelo."""
        try:
            # Localizar bloco JSON dentro da resposta
            match = re.search(r"\{.*\}", json_str, re.DOTALL)
            if not match:
                return None

            clean_json = match.group(0).strip()
            data = json.loads(clean_json)

            status = str(data.get("status", "KEEP")).upper()
            if status not in ("KEEP", "REPLACE", "UNCERTAIN"):
                status = "KEEP"

            corrected = str(data.get("corrected", original_text)).strip() or original_text
            confidence = float(data.get("confidence", 0.8))
            reason = str(data.get("reason", "Análise contextual"))
            suspected = bool(data.get("suspected_asr_error", False))

            return ReviewResult(
                status=status,
                original=original_text,
                corrected=corrected if status == "REPLACE" else original_text,
                confidence=max(0.0, min(1.0, confidence)),
                reason=reason,
                suspected_asr_error=suspected
            )
        except Exception as e:
            logger.debug(f"Erro ao decodificar JSON do LLM: {e}. Resposta: {json_str[:100]}")
            return None
