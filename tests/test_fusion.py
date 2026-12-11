import pytest

from src.score_fusion import fuse, normalize_weights


def test_weights_normalised():
    assert normalize_weights(2, 1, 1) == pytest.approx((0.5, 0.25, 0.25))
    with pytest.raises(ValueError):
        normalize_weights(-1, 1, 1)
    with pytest.raises(ValueError):
        normalize_weights(0, 0, 0)


def test_formula_exact():
    r = fuse(0.8, 0.4, 0.2, (0.5, 0.25, 0.25), threshold=0.5)
    assert r.score == pytest.approx(0.5 * 0.8 + 0.25 * 0.4 + 0.25 * 0.2)
    assert sum(r.contributions.values()) == pytest.approx(r.score)
    assert r.flagged is (r.score >= 0.5)


def test_unavailable_signal_renormalises_and_is_reported():
    r = fuse(0.6, None, 0.2, (0.25, 0.5, 0.25))
    assert r.score == pytest.approx(0.5 * 0.6 + 0.5 * 0.2) and r.unavailable == ["Citation (C)"]
    assert sum(r.weights_used) == pytest.approx(1.0)
    r0 = fuse(0.6, None, 0.2, (0.25, 0.5, 0.25), renormalize_missing=False)
    assert r0.score == pytest.approx(0.25 * 0.6 + 0.25 * 0.2)


def test_all_weighted_signals_missing():
    with pytest.raises(ValueError):
        fuse(None, 0.5, None, (1, 0, 0))


def test_range_check_and_categories():
    with pytest.raises(ValueError):
        fuse(1.5, 0, 0)
    assert "Low" in fuse(0.0, 0.0, 0.0).category
    assert "High" in fuse(1, 1, 1).category
