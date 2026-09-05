"""
Gerenciador de janela de contexto deslizante e memória global de conversação.
"""

from dataclasses import dataclass, field
from typing import Sequence
import logging

from subtitles.models import TranscriptionSegment

logger = logging.getLogger(__name__)


@dataclass
class ConversationState:
    """Estado global resumido da cena/vídeo para ancoragem do LLM."""
    known_speakers: list[str] = field(default_factory=list)
    key_entities: list[str] = field(default_factory=list)  # Nomes, locais, termos recorrentes
    current_topic: str = ""
    formality_register: str = "casual"  # "casual", "polite", "formal"

    def to_dict(self) -> dict:
        return {
            "known_speakers": self.known_speakers,
            "key_entities": self.key_entities,
            "current_topic": self.current_topic,
            "formality_register": self.formality_register,
        }

    def update_from_text(self, text: str) -> None:
        """Atualiza a memória léxica com termos relevantes detectados."""
        if any(k in text for k in ["です", "ます", "ございます", "でしょうか", "いたします"]):
            self.formality_register = "polite"
        elif any(k in text for k in ["だろ", "じゃん", "やん", "ねん", "ぜ", "ぞ"]):
            self.formality_register = "casual"

    def reset(self) -> None:
        """Reseta o estado de contexto após silêncio ou alucinação para evitar contaminação."""
        self.key_entities.clear()
        self.current_topic = ""


class ContextManager:
    """
    Constrói janelas de contexto vizinhas [PREVIOUS] + [TARGET] + [NEXT]
    para avaliação contextual sem sobrecarregar o modelo com o vídeo inteiro.
    """

    def __init__(self, window_size: int = 5):
        self.window_size = max(2, min(10, window_size))
        self.state = ConversationState()

    def get_sliding_window(
        self,
        segments: Sequence[TranscriptionSegment],
        target_index: int
    ) -> tuple[list[TranscriptionSegment], TranscriptionSegment, list[TranscriptionSegment]]:
        """
        Retorna (previous_segments, target_segment, next_segments) filtrando segmentos rejeitados.
        """
        if not segments or target_index < 0 or target_index >= len(segments):
            raise IndexError("Índice de segmento fora do intervalo válido.")

        target = segments[target_index]
        start_prev = max(0, target_index - self.window_size)
        prev_segs = [s for s in segments[start_prev:target_index] if not getattr(s, "is_rejected", False)]

        end_next = min(len(segments), target_index + 1 + self.window_size)
        next_segs = [s for s in segments[target_index + 1:end_next] if not getattr(s, "is_rejected", False)]

        return prev_segs, target, next_segs

    def format_context_prompt(
        self,
        prev_segs: list[TranscriptionSegment],
        target: TranscriptionSegment,
        next_segs: list[TranscriptionSegment]
    ) -> str:
        """Formata o bloco de contexto para envio estruturado ao LLM."""
        prev_lines = [f"- [{s.start:.1f}s]: {s.final_text}" for s in prev_segs if s.final_text.strip()]
        next_lines = [f"- [{s.start:.1f}s]: {s.final_text}" for s in next_segs if s.final_text.strip()]

        prev_str = "\n".join(prev_lines) if prev_lines else "(Início da gravação / sem falas anteriores)"
        next_str = "\n".join(next_lines) if next_lines else "(Fim da gravação / sem falas posteriores)"

        alt_hypotheses = [f"Hipótese {i+1}: '{h.text}' (Confiança: {h.confidence_score:.2f})" 
                          for i, h in enumerate(target.alternative_hypotheses) if h.text != target.text]
        alts_str = "\n".join(alt_hypotheses) if alt_hypotheses else "Nenhuma hipótese acústica secundária disponível."

        suspicion_info = f"Motivos de suspeita ASR: {', '.join(target.suspicion_reasons)}" if target.suspicion_reasons else "Sem anomalia grave detectada."

        prompt = f"""[CONTEXTO ANTERIOR]
{prev_str}

[FALA ATUAL SOB ANÁLISE - TARGET]
Texto Transcrito (Original): "{target.text}"
Confiança Acústica: {target.confidence_score:.2f} ({target.confidence_level})
{suspicion_info}
{alts_str}

[CONTEXTO POSTERIOR]
{next_str}
"""
        return prompt
