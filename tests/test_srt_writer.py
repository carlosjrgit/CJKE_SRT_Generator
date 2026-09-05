"""
Testes de escrita atômica, encoding UTF-8 e validação de arquivos SRT.
"""

from pathlib import Path
import pytest
from subtitles.models import SubtitleBlock
from subtitles.srt_writer import SRTWriter
from subtitles.validators import SubtitleValidator


def test_srt_writer_atomic_and_utf8(tmp_path: Path):
    blocks = [
        SubtitleBlock(index=1, start=1.0, end=3.5, text="Hello world!"),
        SubtitleBlock(index=2, start=4.0, end=6.5, text="日本語の字幕テストです。\n二行目のテキスト。"),
        SubtitleBlock(index=3, start=7.0, end=9.0, text="中文测试字幕。"),
    ]

    target_srt = tmp_path / "output_test.srt"
    result_path = SRTWriter.write(blocks, target_srt, overwrite=True)

    assert result_path.is_file()
    assert result_path.name == "output_test.srt"

    # Ler conteúdo em UTF-8
    content = result_path.read_text(encoding="utf-8")
    assert "00:00:01,000 --> 00:00:03,500" in content
    assert "Hello world!" in content
    assert "日本語の字幕テストです。" in content
    assert "中文测试字幕。" in content
    assert "1\n" in content
    assert "2\n" in content
    assert "3\n" in content


def test_validator_detects_errors():
    # Bloco com erro de timestamp
    invalid_blocks = [
        SubtitleBlock(index=1, start=5.0, end=3.0, text="Invalid"),  # end < start
    ]
    is_valid, errors = SubtitleValidator.validate(invalid_blocks)
    assert is_valid is False
    assert len(errors) > 0


def test_validator_valid_blocks():
    valid_blocks = [
        SubtitleBlock(index=1, start=0.0, end=2.0, text="Valid 1"),
        SubtitleBlock(index=2, start=2.5, end=4.0, text="Valid 2"),
    ]
    is_valid, errors = SubtitleValidator.validate(valid_blocks)
    assert is_valid is True
    assert len(errors) == 0
