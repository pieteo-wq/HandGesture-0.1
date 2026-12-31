"""Tests for One-Euro filter."""

from handgestures.filters import OneEuroFilter, OneEuroFilter2D


def test_one_euro_smooths_jitter_at_rest() -> None:
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    outputs = []
    for i in range(20):
        noisy = 0.5 + (0.01 if i % 2 == 0 else -0.01)
        outputs.append(flt(noisy, t=i * 0.033))

    # Filtered amplitude should be noticeably smaller than +/- 0.01 raw jitter
    tail = outputs[5:]
    assert max(tail) - min(tail) < 0.012


def test_one_euro_2d_reset_reinitializes() -> None:
    flt = OneEuroFilter2D()
    flt(0.1, 0.2, t=0.0)
    flt(0.15, 0.25, t=0.033)
    flt.reset()
    x, y = flt(0.9, 0.8, t=1.0)
    assert x == 0.9
    assert y == 0.8
