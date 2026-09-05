"""
Testes do módulo TimingFixer (correção e sincronização milimétrica de legendas).
Inspirado na suíte de testes e algoritmos do Subtitle Edit.
"""

import pytest
from subtitles.models import SubtitleBlock
from subtitles.timing_fixer import TimingFixer


def test_sort_and_remove_overlaps_basic():
    """Testa se sobreposição direta entre duas legendas é truncada com precisão de gap."""
    blocks = [
        SubtitleBlock(index=1, start=1.0, end=4.0, text="Legenda um"),
        SubtitleBlock(index=2, start=3.0, end=6.0, text="Legenda dois"),  # Inicia antes do fim da 1
    ]

    fixed = TimingFixer.sort_and_remove_overlaps(blocks, min_gap_sec=0.040)
    assert len(fixed) == 2
    # A legenda 1 deve terminar antes de 3.0s com o respiro de 40ms
    assert fixed[0].end <= 3.0 - 0.040
    assert fixed[1].start == 3.0
    assert fixed[0].end < fixed[1].start


def test_sort_and_remove_overlaps_identical_start():
    """Testa se legendas com exatamente o mesmo start time são descoladas ordenadamente."""
    blocks = [
        SubtitleBlock(index=1, start=1.0, end=2.0, text="Fala A"),
        SubtitleBlock(index=2, start=1.0, end=3.0, text="Fala B"),
    ]

    fixed = TimingFixer.sort_and_remove_overlaps(blocks, min_gap_sec=0.040)
    assert len(fixed) == 2
    assert fixed[0].start == 1.0
    assert fixed[1].start >= fixed[0].end + 0.040


def test_enforce_min_duration_with_space():
    """Testa se legenda muito curta é estendida até min_duration quando há espaço."""
    blocks = [
        SubtitleBlock(index=1, start=1.0, end=1.2, text="Oi"),  # 200ms
        SubtitleBlock(index=2, start=5.0, end=6.0, text="Como vai?"),
    ]

    fixed = TimingFixer.enforce_duration_limits(blocks, min_gap_sec=0.040, min_duration_sec=0.8)
    assert len(fixed) == 2
    assert fixed[0].end == pytest.approx(1.8, abs=0.01)  # 1.0 + 0.8s
    assert (fixed[0].end - fixed[0].start) >= 0.8


def test_enforce_min_duration_without_overrunning_next():
    """Testa se extensão de duração respeita o início da próxima legenda."""
    blocks = [
        SubtitleBlock(index=1, start=1.0, end=1.2, text="Oi"),  # 200ms
        SubtitleBlock(index=2, start=1.5, end=3.0, text="Tudo bem?"),  # Inicia em 1.5s
    ]

    fixed = TimingFixer.enforce_duration_limits(blocks, min_gap_sec=0.040, min_duration_sec=0.8)
    assert len(fixed) == 2
    # Não deve ultrapassar 1.5 - 0.04 = 1.46s
    assert fixed[0].end <= 1.5 - 0.040


def test_enforce_max_duration():
    """Testa se legenda que ultrapassa o tempo máximo é truncada."""
    blocks = [
        SubtitleBlock(index=1, start=1.0, end=15.0, text="Frase muito longa..."),
    ]

    fixed = TimingFixer.enforce_duration_limits(blocks, max_duration_sec=7.0)
    assert len(fixed) == 1
    assert fixed[0].end == 8.0  # 1.0 + 7.0s


def test_fix_timings_complete_pipeline():
    """Testa o pipeline completo de fix_timings com ordenação, gaps e renomeação de índices."""
    blocks = [
        SubtitleBlock(index=99, start=5.0, end=6.0, text="Segunda fala"),
        SubtitleBlock(index=10, start=1.0, end=4.5, text="Primeira fala longa"),
        SubtitleBlock(index=3, start=4.0, end=5.2, text="Interrupção"),  # Colide com 1 e 2
    ]

    result = TimingFixer.fix_timings(blocks, min_gap_sec=0.040, min_duration_sec=0.8, max_duration_sec=7.0)
    
    assert len(result) == 3
    # Índices devem ser 1, 2, 3
    assert [b.index for b in result] == [1, 2, 3]
    # Devem estar ordenados
    assert result[0].start < result[1].start < result[2].start
    # Nenhum bloco deve sobrepor o próximo
    for i in range(len(result) - 1):
        assert result[i].end <= result[i+1].start - 0.035  # Respeita o gap de frame
