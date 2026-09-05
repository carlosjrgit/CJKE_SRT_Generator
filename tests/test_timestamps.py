"""
Testes de conversão e integridade de timestamps SRT (incluindo vídeos longos > 10h).
"""

import pytest
from subtitles.models import format_srt_timestamp, parse_srt_timestamp


def test_zero_timestamp():
    assert format_srt_timestamp(0.0) == "00:00:00,000"


def test_seconds_and_millis():
    assert format_srt_timestamp(5.250) == "00:00:05,250"
    assert format_srt_timestamp(59.999) == "00:00:59,999"


def test_minutes_and_hours():
    # 1 minuto e 5 segundos
    assert format_srt_timestamp(65.0) == "00:01:05,000"
    # 1 hora, 23 minutos, 45 segundos e 678 ms
    total_sec = 3600 + (23 * 60) + 45 + 0.678
    assert format_srt_timestamp(total_sec) == "01:23:45,678"


def test_long_durations_over_10_and_100_hours():
    # 10 horas
    assert format_srt_timestamp(36000.0) == "10:00:00,000"
    # 48 horas e 15 minutos
    dur_48h = (48 * 3600) + (15 * 60) + 30.5
    assert format_srt_timestamp(dur_48h) == "48:15:30,500"
    # 120 horas
    assert format_srt_timestamp(120 * 3600) == "120:00:00,000"


def test_negative_timestamp_handling():
    # Deve ser limitado a 00:00:00,000
    assert format_srt_timestamp(-10.5) == "00:00:00,000"


def test_parse_srt_timestamp_roundtrip():
    original_seconds = 3665.450
    formatted = format_srt_timestamp(original_seconds)
    parsed = parse_srt_timestamp(formatted)
    assert abs(parsed - original_seconds) < 0.001


def test_parse_dot_or_comma():
    assert abs(parse_srt_timestamp("01:02:03,456") - 3723.456) < 0.001
    assert abs(parse_srt_timestamp("01:02:03.456") - 3723.456) < 0.001
