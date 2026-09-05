"""
Teste de integração de áudio com FFmpeg e FFprobe gerando mídia sintética.
"""

from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from media.probe import MediaAnalyzer, check_ffmpeg_installed
from media.audio_extractor import AudioExtractor


def test_ffmpeg_probe_and_audio_extraction(tmp_path: Path):
    is_installed, _ = check_ffmpeg_installed()
    if not is_installed:
        pytest.skip("FFmpeg/FFprobe não instalado no ambiente.")

    test_video = tmp_path / "synthetic_test.mkv"

    # Gerar vídeo sintético de 3 segundos com tom de áudio de 440Hz
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:v", "libx264",
        "-c:a", "aac",
        "-metadata:s:a:0", "language=jpn",
        "-metadata:s:a:0", "title=Japanese Track",
        str(test_video)
    ]

    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    res = subprocess.run(cmd, capture_output=True, creationflags=flags)
    assert res.returncode == 0
    assert test_video.is_file()

    # 1. Testar MediaAnalyzer
    media_info = MediaAnalyzer.analyze(test_video)
    assert media_info.duration_sec >= 2.9
    assert len(media_info.audio_tracks) == 1
    track = media_info.audio_tracks[0]
    assert track.language == "jpn"
    assert track.title == "Japanese Track"
    assert track.codec.lower() == "aac"

    # 2. Testar AudioExtractor (decodifica para numpy float32 16kHz)
    audio_pcm = AudioExtractor.extract_chunk_to_numpy(
        video_path=test_video,
        start_sec=0.0,
        end_sec=2.0,
        audio_track_index=0
    )

    assert isinstance(audio_pcm, np.ndarray)
    assert audio_pcm.dtype == np.float32
    # 2 segundos a 16000 Hz = ~32000 amostras
    assert len(audio_pcm) == pytest.approx(32000, abs=1600)
    # Valores normalizados em [-1.0, 1.0]
    assert np.max(np.abs(audio_pcm)) > 0.01
    assert np.max(np.abs(audio_pcm)) <= 1.0
