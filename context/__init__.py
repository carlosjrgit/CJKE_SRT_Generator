"""
Módulo de gestão de contexto, janela deslizante e integração com LLM local.
"""

from context.context_manager import ContextManager, ConversationState
from context.local_llm import LocalLLMProvider, OllamaProvider, ReviewResult

__all__ = ["ContextManager", "ConversationState", "LocalLLMProvider", "OllamaProvider", "ReviewResult"]
