"""Tests for the instrument behind optimization_is_a_lottery.py: a table is only worth reading if these pass."""
import numpy as np

import optimization_is_a_lottery as demo


def test_pbo_is_about_half_on_pure_noise():
    # 40 draws, not 12: the mean of 12 sat only about 2.5 standard deviations inside this window, so a different
    # numpy random stream could fail it roughly one run in two hundred. A statistical test has to pin a rate, not a lucky draw.
    rng = np.random.default_rng(1)
    values = [demo.pbo(rng.normal(0.0, 0.01, (demo.T, 100))) for _ in range(40)]
    assert 0.40 < float(np.mean(values)) < 0.65


def test_pbo_is_near_zero_when_one_setting_really_is_better():
    rng = np.random.default_rng(2)
    values = []
    for _ in range(8):
        m = rng.normal(0.0, 0.01, (demo.T, 100))
        m[:, 0] += 0.003          # daily Sharpe 0.3, about 4.8 a year: a real and very large edge in column 0
        values.append(demo.pbo(m))
    assert float(np.mean(values)) < 0.05


def test_pbo_ignores_an_edge_that_every_setting_shares():
    """PBO is rank-based: a real edge common to all settings does not move it, by construction."""
    # 40 draws for the same reason as in the pure-noise test above.
    rng = np.random.default_rng(4)
    values = [demo.pbo(rng.normal(0.0, 0.01, (demo.T, 100)) + 0.0015) for _ in range(40)]
    assert 0.40 < float(np.mean(values)) < 0.65


def test_strategy_returns_do_not_look_ahead():
    rng = np.random.default_rng(3)
    r1 = rng.normal(0.0, 0.01, demo.T)
    r2 = r1.copy()
    k = 400
    r2[k + 1:] = rng.normal(0.0, 0.05, demo.T - k - 1)    # change only the future
    a, b = demo.strategy_matrix(r1), demo.strategy_matrix(r2)
    assert np.array_equal(a[:k + 1], b[:k + 1])


def test_oracle_sharpe_label_matches_the_generator():
    k, n = 0.12, 1_000_000
    rng = np.random.default_rng(5)
    eps = rng.normal(0.0, demo.VOL, n)
    mu = demo.drift_path(rng, k, n)
    r = eps.copy()
    r[1:] += mu[:-1]
    earned = np.sign(mu[:-1]) * r[1:]
    sr = earned.mean() / earned.std() * np.sqrt(demo.ANN)
    want = k * np.sqrt(2.0 / np.pi) * np.sqrt(demo.ANN)
    assert abs(sr - want) / want < 0.04
    assert np.allclose(demo.market(np.random.default_rng(5), k, n), r)     # market() composes exactly these pieces


def test_flat_strategy_has_zero_sharpe_not_nan():
    m = np.zeros((100, 3))
    m[:, 1] = np.linspace(-0.01, 0.02, 100)
    s = demo.sharpe(m)
    assert s[0] == 0.0 and np.isfinite(s).all()
