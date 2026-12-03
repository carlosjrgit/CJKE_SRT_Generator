"""
Passagem de Recuperação de Cobertura (MissingSpeechRecoveryPass).
Analisa lacunas onde o VAD ou Whisper falharam na 1ª passagem, extraindo janelas com
contexto acústico ampliado e retranscrevendo com vad_filter=False para recuperar falas perdidas.
"""

from typing import Sequence
import logging
import numpy as np

from core.config import AUDIO_CONFIG
from subtitles.models import TranscriptionSegment, WordTiming, ConfidenceLevel
from transcription.coverage_map import UncoveredSpeechGap
from transcription.confidence import ConfidenceAnalyzer
from transcription.hallucination_detector import HallucinationDetector
from transcription.repetition_detector import RepetitionDetector
from transcription.microsegment_validator import MicroSegmentValidator

logger = logging.getLogger(__name__)


class MissingSpeechRecoveryPass:
    """
    Executa a recuperação cirúrgica de falas omitidas pela 1ª passagem.
    """

    @classmethod
    def recover_gaps(
        cls,
        engine,
        audio_chunk_data: np.ndarray,
        gaps: Sequence[UncoveredSpeechGap],
        chunk_start_sec: float,
        language: str = "ja",
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        padding_sec: float = 0.35,
        hotwords: str | None = None,
        noise_floor_rms: float | None = None,
    ) -> list[TranscriptionSegment]:
        """
        Transcreve as lacunas suspeitas com vad_filter=False e valida hipóteses geradas.
        """
        if not gaps or len(audio_chunk_data) == 0:
            return []

        recovered_segments: list[TranscriptionSegment] = []
        chunk_len_sec = len(audio_chunk_data) / sample_rate

        for i, gap in enumerate(gaps):
            # Calcular janela local com padding contextual
            local_gap_start = max(0.0, (gap.start_sec - chunk_start_sec) - padding_sec)
            local_gap_end = min(chunk_len_sec, (gap.end_sec - chunk_start_sec) + padding_sec)

            start_sample = int(local_gap_start * sample_rate)
            end_sample = int(local_gap_end * sample_rate)
            gap_audio = audio_chunk_data[start_sample:end_sample]

            if len(gap_audio) < int(0.25 * sample_rate):
                continue

            logger.info(
                f"[RECOVERY PASS] Investigando lacuna #{i+1} [{gap.start_sec:.2f}s - {gap.end_sec:.2f}s] "
                f"(Duração: {gap.duration:.2f}s, Razão ruído: {gap.noise_floor_ratio:.1f}x)..."
            )

            try:
                # Transcrição focada com vad_filter=False porque o VAD já falhou ao detectar este trecho
                rec_kwargs = {
                    "language": language,
                    "task": "transcribe",
                    "word_timestamps": True,
                    "condition_on_previous_text": False,
                    "vad_filter": False,  # Essencial para recuperar o que o VAD cortou!
                    "beam_size": 6,
                    "best_of": 6,
                    "temperature": [0.0, 0.2],
                    "repetition_penalty": 1.0,
                    "no_repeat_ngram_size": 0,
                    "initial_prompt": None,
                }
                if hotwords:
                    rec_kwargs["hotwords"] = hotwords

                transcribe_generator, _ = engine._model.transcribe(
                    gap_audio,
                    **rec_kwargs
                )

                for r in transcribe_generator:
                    text_clean = r.text.strip()
                    if not text_clean:
                        continue

                    # 1. Checagem de alucinações e repetição
                    is_rep, rep_reason = RepetitionDetector.is_extreme_repetition(text_clean)
                    if is_rep:
                        logger.debug(f"[RECOVERY REJEIÇÃO] Repetição extrema descartada: '{text_clean}' ({rep_reason})")
                        continue

                    # 2. Construir palavras absolutas
                    words: list[WordTiming] = []
                    if r.words:
                        for w in r.words:
                            abs_w_start = chunk_start_sec + local_gap_start + float(w.start)
                            abs_w_end = chunk_start_sec + local_gap_start + float(w.end)
                            words.append(WordTiming(
                                word=w.word,
                                start=abs_w_start,
                                end=abs_w_end,
                                probability=float(w.probability),
                            ))

                    # Se houver timestamps de palavras, usar para ajustar início e fim com precisão
                    seg_start = words[0].start if words else (chunk_start_sec + local_gap_start + float(r.start))
                    seg_end = words[-1].end if words else (chunk_start_sec + local_gap_start + float(r.end))

                    rec_seg = TranscriptionSegment(
                        id=10000 + len(recovered_segments) + 1,
                        start=seg_start,
                        end=seg_end,
                        text=text_clean,
                        words=words,
                        no_speech_prob=float(getattr(r, "no_speech_prob", 0.0)),
                        avg_logprob=float(getattr(r, "avg_logprob", -0.5)),
                        compression_ratio=float(getattr(r, "compression_ratio", 1.0)),
                        origin="RECOVERY",
                        acoustic_score=gap.energy_rms,
                    )

                    # 3. Validar se não é microsegmento fisicamente impossível
                    is_phys_valid, _ = MicroSegmentValidator.validate(rec_seg, language=language)
                    if not is_phys_valid:
                        continue

                    # 4. Avaliar confiança
                    rec_seg = ConfidenceAnalyzer.evaluate_segment(rec_seg, language=language)

                    # 4b. Passar pelo SpeechGate para impedir que gemidos puros, respiração ou zumbido
                    # mecânico recuperados da lacuna sejam injetados como legenda
                    from transcription.speech_gate import SpeechGate, GateDecision
                    gate_decision = SpeechGate.evaluate(
                        rec_seg,
                        audio_slice=gap_audio,
                        sample_rate=sample_rate,
                        noise_floor_rms=noise_floor_rms,
                    )
                    if gate_decision == GateDecision.NON_SPEECH:
                        logger.debug(f"[RECOVERY REJEIÇÃO] SpeechGate classificou lacuna recuperada como NON_SPEECH: '{text_clean}'")
                        continue

                    # 5. Descartar se for alucinação típica
                    if HallucinationDetector.is_hallucination(rec_seg, language=language):
                        continue

                    # Só aceitar segmentos recuperados que tenham plausibilidade acústica mínima
                    # (evita transformar mero ruído de fundo em fala)
                    if rec_seg.avg_logprob < -1.15 or rec_seg.no_speech_prob > 0.65 or rec_seg.confidence_score < 0.40:
                        logger.debug(f"[RECOVERY REJEIÇÃO] Confiança insuficiente para fala recuperada: '{text_clean}'")
                        continue

                    logger.info(
                        f"[RECOVERY SUCESSO] Fala recuperada com sucesso [{rec_seg.start:.2f}s - {rec_seg.end:.2f}s] "
                        f"(Score: {rec_seg.confidence_score:.2f}): '{rec_seg.text}'"
                    )
                    recovered_segments.append(rec_seg)

            except Exception as e:
                logger.warning(f"Falha ao processar lacuna de recuperação [{gap.start_sec:.1f}s-{gap.end_sec:.1f}s]: {e}")

        return recovered_segments
