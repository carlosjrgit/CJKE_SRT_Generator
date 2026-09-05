"""
Módulo de alinhamento fonético avançado e diarização de falantes (opcional).
"""

from alignment.diarizer import OptionalDiarizer
from alignment.word_aligner import OptionalWordAligner

__all__ = ["OptionalDiarizer", "OptionalWordAligner"]
