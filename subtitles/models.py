"""
Modelos de dados para representação de palavras, segmentos e blocos de legenda SRT.
"""

from dataclasses import dataclass, field, asdict
import re


def format_srt_timestamp(seconds: float) -> str:
    """
    Converte segundos (float) para o formato padrão SRT: HH:MM:SS,mmm
    Suporta durações superiores a 10 e 100 horas com total precisão.
    """
    if seconds < 0:
        seconds = 0.0

    total_millis = int(round(seconds * 1000.0))
    hours = total_millis // 3_600_000
    remainder = total_millis % 3_600_000
    minutes = remainder // 60_000
    remainder = remainder % 60_000
    secs = remainder // 1000
    millis = remainder % 1000

    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def parse_srt_timestamp(timestamp_str: str) -> float:
    """
    Converte uma string no formato 'HH:MM:SS,mmm' ou 'HH:MM:SS.mmm' para segundos (float).
    """
    ts = timestamp_str.strip().replace(".", ",")
    pattern = r"(\d+):(\d{2}):(\d{2}),(\d{3})"
    match = re.match(pattern, ts)
    if not match:
        raise ValueError(f"Timestamp SRT inválido: {timestamp_str}")

    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int(match.group(4))

    return (hours * 3600.0) + (minutes * 60.0) + seconds + (millis / 1000.0)


@dataclass
class WordTiming:
    """Marcação temporal de uma palavra ou caractere individual."""
    word: str
    start: float
    end: float
    probability: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "WordTiming":
        return cls(
            word=data.get("word", ""),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            probability=float(data.get("probability", 1.0)),
        )


class ConfidenceLevel:
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    VERY_LOW = "VERY_LOW"
    UNCERTAIN = "UNCERTAIN"


class RejectionReason:
    """Motivos estruturados de rejeição/descarte de segmentos inválidos ou ruídos."""
    NON_SPEECH = "NON_SPEECH"
    EXTREME_REPETITION = "EXTREME_REPETITION"
    IMPOSSIBLE_TEXT_RATE = "IMPOSSIBLE_TEXT_RATE"
    HIGH_COMPRESSION_RATIO = "HIGH_COMPRESSION_RATIO"
    LOW_ACOUSTIC_CONFIDENCE = "LOW_ACOUSTIC_CONFIDENCE"
    MICRO_SEGMENT = "MICRO_SEGMENT"
    HALLUCINATION_PATTERN = "HALLUCINATION_PATTERN"
    OVERLAP_DUPLICATE = "OVERLAP_DUPLICATE"


@dataclass
class TranscriptionSegment:
    """Segmento bruto ou refinado emitido pelo Whisper contendo texto, palavras e metadados."""
    id: int
    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0
    compression_ratio: float = 1.0
    confidence_score: float = 1.0
    confidence_level: str = ConfidenceLevel.HIGH
    is_suspicious: bool = False
    suspicion_reasons: list[str] = field(default_factory=list)
    alternative_hypotheses: list["TranscriptionSegment"] = field(default_factory=list)
    speaker_id: str | None = None
    morphology_tokens: list[dict] = field(default_factory=list)
    reviewed_text: str | None = None
    is_rejected: bool = False
    rejection_reason: str | None = None
    acoustic_score: float = 1.0
    origin: str = "FIRST_PASS"  # "FIRST_PASS", "RETRY", "RECOVERY", "LLM_REVIEW"

    @property
    def duration(self) -> float:
        """Duração em segundos do segmento."""
        return max(0.0, self.end - self.start)

    @property
    def final_text(self) -> str:
        """Retorna o texto revisado se houver, senão o texto original."""
        return self.reviewed_text if self.reviewed_text is not None else self.text

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
            "no_speech_prob": self.no_speech_prob,
            "avg_logprob": self.avg_logprob,
            "compression_ratio": self.compression_ratio,
            "confidence_score": self.confidence_score,
            "confidence_level": self.confidence_level,
            "is_suspicious": self.is_suspicious,
            "suspicion_reasons": self.suspicion_reasons,
            "alternative_hypotheses": [h.to_dict() for h in self.alternative_hypotheses],
            "speaker_id": self.speaker_id,
            "morphology_tokens": self.morphology_tokens,
            "reviewed_text": self.reviewed_text,
            "is_rejected": self.is_rejected,
            "rejection_reason": self.rejection_reason,
            "acoustic_score": self.acoustic_score,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TranscriptionSegment":
        words_data = data.get("words", [])
        words = [WordTiming.from_dict(w) for w in words_data]
        alts_data = data.get("alternative_hypotheses", [])
        alts = [cls.from_dict(a) for a in alts_data] if alts_data else []

        return cls(
            id=int(data.get("id", 0)),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            text=data.get("text", ""),
            words=words,
            no_speech_prob=float(data.get("no_speech_prob", 0.0)),
            avg_logprob=float(data.get("avg_logprob", 0.0)),
            compression_ratio=float(data.get("compression_ratio", 1.0)),
            confidence_score=float(data.get("confidence_score", 1.0)),
            confidence_level=str(data.get("confidence_level", ConfidenceLevel.HIGH)),
            is_suspicious=bool(data.get("is_suspicious", False)),
            suspicion_reasons=list(data.get("suspicion_reasons", [])),
            alternative_hypotheses=alts,
            speaker_id=data.get("speaker_id"),
            morphology_tokens=list(data.get("morphology_tokens", [])),
            reviewed_text=data.get("reviewed_text"),
            is_rejected=bool(data.get("is_rejected", False)),
            rejection_reason=data.get("rejection_reason"),
            acoustic_score=float(data.get("acoustic_score", 1.0)),
            origin=str(data.get("origin", "FIRST_PASS")),
        )


@dataclass
class SubtitleBlock:
    """Bloco formatado pronto para o arquivo SRT."""
    index: int
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def formatted_start(self) -> str:
        return format_srt_timestamp(self.start)

    @property
    def formatted_end(self) -> str:
        return format_srt_timestamp(self.end)

    def to_srt_entry(self) -> str:
        """Gera o bloco SRT com índice, tempo e texto."""
        lines = [
            str(self.index),
            f"{self.formatted_start} --> {self.formatted_end}",
            self.text.strip(),
            ""  # Linha em branco separadora
        ]
        return "\n".join(lines)
