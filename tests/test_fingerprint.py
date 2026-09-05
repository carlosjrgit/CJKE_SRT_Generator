"""
Testes de integridade, unicidade e performance do Fast Fingerprint.
"""

from pathlib import Path
import time
import pytest
from persistence.fingerprint import VideoFingerprint


def test_fingerprint_determinism(tmp_path: Path):
    dummy_file = tmp_path / "video_sample.mkv"
    dummy_file.write_bytes(b"A" * (5 * 1024 * 1024))  # 5 MB

    fp1 = VideoFingerprint.calculate(dummy_file, duration_sec=120.0)
    fp2 = VideoFingerprint.calculate(dummy_file, duration_sec=120.0)

    assert fp1 == fp2
    assert len(fp1) == 32


def test_fingerprint_sensitivity(tmp_path: Path):
    dummy_file1 = tmp_path / "video_1.mkv"
    dummy_file2 = tmp_path / "video_2.mkv"

    dummy_file1.write_bytes(b"A" * (5 * 1024 * 1024))
    dummy_file2.write_bytes(b"B" * (5 * 1024 * 1024))

    fp1 = VideoFingerprint.calculate(dummy_file1, duration_sec=120.0)
    fp2 = VideoFingerprint.calculate(dummy_file2, duration_sec=120.0)

    assert fp1 != fp2


def test_fingerprint_duration_sensitivity(tmp_path: Path):
    dummy_file = tmp_path / "video_sample.mkv"
    dummy_file.write_bytes(b"A" * (5 * 1024 * 1024))

    fp1 = VideoFingerprint.calculate(dummy_file, duration_sec=120.0)
    fp2 = VideoFingerprint.calculate(dummy_file, duration_sec=125.0)

    assert fp1 != fp2


def test_fingerprint_speed(tmp_path: Path):
    dummy_file = tmp_path / "large_dummy.mkv"
    dummy_file.write_bytes(b"0" * (10 * 1024 * 1024))  # 10 MB

    start = time.time()
    _ = VideoFingerprint.calculate(dummy_file, duration_sec=3600.0)
    elapsed = time.time() - start

    # Deve executar em menos de 100ms
    assert elapsed < 0.1
