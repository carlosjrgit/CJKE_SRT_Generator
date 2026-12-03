"""
Mapeamento de Cobertura Temporal de Fala (SpeechCoverageMap).
Identifica lacunas temporais (gaps) onde há energia acústica significativa acima do piso de ruído,
mas nenhum segmento foi emitido pelo Whisper na primeira passagem.
"""

from dataclasses import dataclass, asdict
from typing import Sequence
import logging
import numpy as np

from core.config import AUDIO_CONFIG
from subtitles.models import TranscriptionSegment

logger = logging.getLogger(__name__)


@dataclass
class UncoveredSpeechGap:
    """Representação de uma lacuna temporal de áudio suspeita de conter fala perdida."""
    start_sec: float
    end_sec: float
    energy_rms: float
    noise_floor_ratio: float
    reason: str = "POTENTIAL_UNTRANSCRIBED_SPEECH"

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_dict(self) -> dict:
        return asdict(self)


class SpeechCoverageMap:
    """
    Compara a atividade acústica temporal do áudio contra os intervalos
    cobertos por segmentos de transcrição para descobrir falas omitidas.
    """

    @classmethod
    def find_uncovered_speech_gaps(
        cls,
        audio_data: np.ndarray,
        segments: Sequence[TranscriptionSegment],
        chunk_start_sec: float = 0.0,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        noise_floor_rms: float = 0.002,
        min_gap_duration_sec: float = 0.40,
        max_gap_duration_sec: float = 12.0,
        frame_ms: int = 100,
    ) -> list[UncoveredSpeechGap]:
        """
        Retorna a lista de janelas onde há evidência de fala mas ausência de legenda.
        """
        if len(audio_data) == 0:
            return []

        chunk_duration = len(audio_data) / sample_rate
        frame_samples = max(1, int((frame_ms / 1000.0) * sample_rate))
        num_frames = len(audio_data) // frame_samples

        if num_frames == 0:
            return []

        # 1. Calcular energia RMS por frame
        reshaped = audio_data[: num_frames * frame_samples].reshape((num_frames, frame_samples))
        frame_rms = np.sqrt(np.mean(reshaped**2, axis=1))

        # 2. Criar máscara de cobertura de segmentos transcritos
        covered_mask = np.zeros(num_frames, dtype=bool)
        for seg in segments:
            if getattr(seg, "is_rejected", False):
                continue
            # Converter timestamps absolutos para locais do chunk
            local_start = max(0.0, seg.start - chunk_start_sec)
            local_end = min(chunk_duration, seg.end - chunk_start_sec)
            if local_end > local_start:
                start_frame = int((local_start / chunk_duration) * num_frames)
                end_frame = int((local_end / chunk_duration) * num_frames)
                start_frame = max(0, min(num_frames, start_frame))
                end_frame = max(0, min(num_frames, end_frame + 1))
                covered_mask[start_frame:end_frame] = True

        # 3. Identificar trechos contíguos não cobertos com energia acústica ou assinatura espectral de voz
        activity_threshold = max(0.0018, noise_floor_rms * 1.3)

        from core.config import FEATURE_FLAGS
        spectral_mask = None
        if getattr(FEATURE_FLAGS, "use_spectral_analysis", False):
            from media.spectral_analyzer import SpectralAnalyzer
            spectral_mask = SpectralAnalyzer.compute_spectral_activity_mask(
                audio_data=audio_data,
                sample_rate=sample_rate,
                frame_ms=frame_ms,
                noise_floor_rms=noise_floor_rms,
            )

        gaps: list[UncoveredSpeechGap] = []
        in_gap = False
        gap_start_frame = 0

        for f in range(num_frames):
            is_uncovered = not covered_mask[f]
            if spectral_mask is not None and f < len(spectral_mask):
                # Quando análise espectral está ativa, spectral_mask já combina energia RMS,
                # formantes vocais e banda de sussurros, suprimindo zumbido mecânico puro e respiração pura.
                has_energy = bool(spectral_mask[f])
            else:
                has_energy = bool(frame_rms[f] >= activity_threshold)

            if is_uncovered and has_energy:
                if not in_gap:
                    in_gap = True
                    gap_start_frame = f
            else:
                if in_gap:
                    in_gap = False
                    cls._evaluate_and_add_gap(
                        gaps,
                        gap_start_frame,
                        f,
                        frame_rms,
                        num_frames,
                        chunk_duration,
                        chunk_start_sec,
                        noise_floor_rms,
                        min_gap_duration_sec,
                        max_gap_duration_sec
                    )

        # Tratar gap que alcança o final do chunk
        if in_gap:
            cls._evaluate_and_add_gap(
                gaps,
                gap_start_frame,
                num_frames,
                frame_rms,
                num_frames,
                chunk_duration,
                chunk_start_sec,
                noise_floor_rms,
                min_gap_duration_sec,
                max_gap_duration_sec
            )

        if gaps:
            logger.info(f"[COVERAGE MAP] {len(gaps)} lacuna(s) suspeitas de fala não transcrita detectadas no chunk.")

        return gaps

    @staticmethod
    def _evaluate_and_add_gap(
        gaps: list[UncoveredSpeechGap],
        start_frame: int,
        end_frame: int,
        frame_rms: np.ndarray,
        num_frames: int,
        chunk_duration: float,
        chunk_start_sec: float,
        noise_floor_rms: float,
        min_gap_sec: float,
        max_gap_sec: float
    ) -> None:
        """Valida e adiciona uma lacuna se atender aos critérios de duração e razão de energia."""
        gap_frames = end_frame - start_frame
        if gap_frames <= 0:
            return

        gap_start_sec = (start_frame / num_frames) * chunk_duration
        gap_end_sec = (end_frame / num_frames) * chunk_duration
        dur = gap_end_sec - gap_start_sec

        if dur < min_gap_sec:
            return

        # Se a lacuna for excessivamente longa, limitar para janelas analisáveis
        if dur > max_gap_sec:
            gap_end_sec = gap_start_sec + max_gap_sec
            dur = max_gap_sec

        gap_slice_rms = frame_rms[start_frame:end_frame]
        mean_rms = float(np.mean(gap_slice_rms))
        ratio = mean_rms / max(0.0001, noise_floor_rms)

        # Exigir que a lacuna tenha pelo menos 1.4x o piso de ruído
        if ratio >= 1.4:
            gaps.append(UncoveredSpeechGap(
                start_sec=chunk_start_sec + gap_start_sec,
                end_sec=chunk_start_sec + gap_end_sec,
                energy_rms=mean_rms,
                noise_floor_ratio=ratio,
                reason="SUSPECTED_MISSED_SPEECH"
            ))
