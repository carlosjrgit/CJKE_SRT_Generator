"""
Decodificador de segunda passagem (RetryDecoder) para retranscrição seletiva de trechos suspeitos.
"""

from typing import Sequence
import logging
import numpy as np

from core.config import AUDIO_CONFIG
from subtitles.models import TranscriptionSegment, WordTiming, ConfidenceLevel
from transcription.confidence import ConfidenceAnalyzer
from transcription.hallucination_detector import HallucinationDetector

logger = logging.getLogger(__name__)


class RetryDecoder:
    """
    Executa uma segunda passagem acústica seletiva com parâmetros enriquecidos
    (beam search maior, temperaturas alternativas, prompt contextual e padding de áudio)
    apenas para segmentos com baixa confiança ou suspeita de erro.
    """

    @classmethod
    def refine_segments(
        cls,
        engine,
        audio_chunk_data: np.ndarray,
        segments: Sequence[TranscriptionSegment],
        chunk_start_sec: float,
        language: str = "ja",
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        context_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> list[TranscriptionSegment]:
        """
        Varre os segmentos transcritos e reprocessa somente os que precisam de reavaliação.
        """
        if not segments or len(audio_chunk_data) == 0:
            return list(segments)

        refined: list[TranscriptionSegment] = []

        for seg in segments:
            # 1. Filtro imediato de repetição extrema (loops tipo ららら, うぅぅ, あ〜〜)
            from transcription.repetition_detector import RepetitionDetector
            is_rep, rep_reason = RepetitionDetector.is_extreme_repetition(seg.text)
            if is_rep:
                logger.info(f"[RETRY GUARD] Descartando loop de repetição extrema #{seg.id}: '{seg.text}' ({rep_reason})")
                continue

            # 2. Filtro imediato de microsegmentos e taxa impossível
            from transcription.microsegment_validator import MicroSegmentValidator
            is_phys_valid, phys_reason = MicroSegmentValidator.validate(seg, language=language)
            if not is_phys_valid:
                logger.info(f"[RETRY GUARD] Descartando microsegmento/taxa impossível #{seg.id}: '{seg.text}' ({phys_reason})")
                continue

            # Não reprocessar se a confiança for alta e não houver suspeita
            if seg.confidence_level == ConfidenceLevel.HIGH and not seg.is_suspicious:
                refined.append(seg)
                continue

            # Se for alucinação clássica, descartar
            if HallucinationDetector.is_hallucination(seg, language=language):
                continue

            # Calcular janela de áudio local dentro do chunk com padding acústico configurável
            padding_sec = getattr(AUDIO_CONFIG, "retry_padding_sec", 0.30)
            local_start_sec = max(0.0, (seg.start - chunk_start_sec) - padding_sec)
            local_end_sec = min(len(audio_chunk_data) / sample_rate, (seg.end - chunk_start_sec) + padding_sec)

            start_sample = int(local_start_sec * sample_rate)
            end_sample = int(local_end_sec * sample_rate)
            slice_audio = audio_chunk_data[start_sample:end_sample]

            # 3. SpeechGate: Verificar se o áudio realmente possui fala linguística antes de tentar decodificar
            from transcription.speech_gate import SpeechGate, GateDecision
            gate_decision = SpeechGate.evaluate(seg, slice_audio, sample_rate=sample_rate)
            if gate_decision == GateDecision.NON_SPEECH:
                logger.info(f"[SPEECH GATE] Segmento #{seg.id} classificado como NON_SPEECH. Descartando sem retry: '{seg.final_text}'")
                continue

            if len(slice_audio) < int(0.25 * sample_rate):
                # Áudio muito curto
                if seg.confidence_score >= 0.55:
                    refined.append(seg)
                continue

            logger.info(
                f"[RETRY ASR] Retranscrevendo segmento suspeito #{seg.id} "
                f"[{seg.start:.2f}s - {seg.end:.2f}s] (Confiança: {seg.confidence_score:.2f}): '{seg.final_text}'"
            )

            try:
                # 2ª Passagem: Parâmetros controlados.
                # Como a janela já foi selecionada previamente como fala suspeita,
                # usamos vad_filter=False para não reaplicar o corte do VAD que truncou a fala original.
                retry_kwargs = {
                    "language": language,
                    "task": "transcribe",
                    "word_timestamps": True,
                    "condition_on_previous_text": False,  # Sem contaminação de contexto em cascata
                    "vad_filter": False,                 # Evita repetir o mesmo corte errôneo do VAD
                    "beam_size": 6,
                    "best_of": 6,
                    "repetition_penalty": 1.0,           # Neutro para permitir reduplicações válidas
                    "no_repeat_ngram_size": 0,           # 0 = desativado (sem bloqueio de repetições naturais)
                    "temperature": [0.0, 0.2],           # Temperaturas determinísticas estritas
                    "initial_prompt": None,              # Prompt limpo para não forçar alucinação
                }
                if hotwords:
                    retry_kwargs["hotwords"] = hotwords

                retry_generator, _ = engine._model.transcribe(
                    slice_audio,
                    **retry_kwargs
                )

                retry_results = list(retry_generator)
                if not retry_results:
                    if seg.confidence_score >= 0.45:
                        refined.append(seg)
                    continue

                alt_words: list[WordTiming] = []
                alt_texts: list[str] = []
                alt_start = seg.start
                alt_end = seg.end

                for r in retry_results:
                    alt_texts.append(r.text.strip())
                    if r.words:
                        for w in r.words:
                            abs_w_start = chunk_start_sec + local_start_sec + float(w.start)
                            abs_w_end = chunk_start_sec + local_start_sec + float(w.end)
                            alt_words.append(WordTiming(
                                word=w.word,
                                start=abs_w_start,
                                end=abs_w_end,
                                probability=float(w.probability),
                            ))

                full_alt_text = "".join(alt_texts) if language in ("ja", "zh") else " ".join(alt_texts)
                if alt_words:
                    alt_start = alt_words[0].start
                    alt_end = alt_words[-1].end

                alt_seg = TranscriptionSegment(
                    id=seg.id,
                    start=alt_start,
                    end=alt_end,
                    text=full_alt_text,
                    words=alt_words,
                    no_speech_prob=float(getattr(retry_results[0], "no_speech_prob", 0.0)),
                    avg_logprob=float(getattr(retry_results[0], "avg_logprob", seg.avg_logprob)),
                    compression_ratio=float(getattr(retry_results[0], "compression_ratio", 1.0)),
                    origin="RETRY",
                )
                alt_seg = ConfidenceAnalyzer.evaluate_segment(alt_seg, language=language)

                # 4. CandidateSelector: Prioridade acústica e descarte de hipóteses ruins
                from transcription.candidate_selector import TranscriptionCandidateSelector
                best_cand, rej_reason = TranscriptionCandidateSelector.select_best_candidate([seg, alt_seg], language=language)

                if best_cand is not None:
                    if best_cand == alt_seg and alt_seg.text != seg.text:
                        logger.info(f"[RETRY SUCESSO] Hipótese alternativa adotada: '{alt_seg.text}' (Score: {alt_seg.confidence_score:.2f})")
                        alt_seg.alternative_hypotheses.append(seg)
                        refined.append(alt_seg)
                    else:
                        seg.alternative_hypotheses.append(alt_seg)
                        refined.append(seg)
                else:
                    logger.info(f"[RETRY DECISÃO] Ambas as hipóteses fracas/inválidas. Descartando segmento #{seg.id} ({rej_reason})")

            except Exception as e:
                logger.warning(f"Falha na retranscrição do segmento #{seg.id}: {e}. Mantendo hipótese original.")
                refined.append(seg)

        return refined
