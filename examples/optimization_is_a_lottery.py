"""Optimisation is a lottery: pure noise, optimised until it looks good.

An EA-style optimisation grid (moving-average crossover, long/short/both) is run over
price series that contain NO edge by construction. The "best" setting is picked by
in-sample Sharpe, then we look at three things:

  1. how good the winner LOOKS in-sample,
  2. what it does on a hold-out it never saw,
  3. the Probability of Backtest Overfitting (CSCV; Bailey, Borwein, Lopez de Prado
     & Zhu): how often the in-sample winner lands in the bottom half out of sample.

The same pipeline then runs on markets with a PLANTED, slowly varying drift of
increasing strength. That is the positive control: an instrument that cannot tell
noise from a real effect is worthless, and the table shows how big a real effect
has to be before this kind of check can see it at all.

No transaction costs are charged (generous to the strategy: costs only make it worse).

Run:  python examples/optimization_is_a_lottery.py      (numpy only, a couple of minutes; the seed is fixed)
Test: python -m pytest examples/test_optimization_demo.py -q
Write-up: docs/optimization_is_a_lottery.md
"""
from itertools import combinations

import numpy as np

ANN = 252                  # trading days per year
T = 756                    # 12 blocks of 63 days: three years of daily bars
S = 12                     # CSCV blocks
N_MARKETS = 300            # simulated markets per scenario
SEED = 2026
VOL = 0.01                 # daily volatility of the simulated market
RHO = 0.98                 # persistence of the planted drift (half-life about 34 days)
HOLDOUT = 0.30             # the last 30 % of the history is never used for picking
FASTS = range(3, 63, 3)
SLOWS = range(20, 130, 10)
SIDES = ("both", "long", "short")
PAIRS = [(f, s) for f in FASTS for s in SLOWS if f < s]
DRIFT_STRENGTHS = (0.0, 0.03, 0.06, 0.12)    # sd of the planted daily drift, as a fraction of VOL
SPLIT = int(T * (1.0 - HOLDOUT))             # bars 0..SPLIT-1 are in-sample, the rest is the hold-out

COMBOS = np.array(list(combinations(range(S), S // 2)))
MASK = np.zeros((len(COMBOS), S))
MASK[np.arange(len(COMBOS))[:, None], COMBOS] = 1.0


def moving_average(x, n):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.zeros(len(x))
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def strategy_matrix(r):
    """T x N daily returns of every setting. Decided on data up to t, earns r[t+1]."""
    price = np.exp(np.cumsum(r))
    ma = {n: moving_average(price, n) for n in set(FASTS) | set(SLOWS)}
    cols = []
    for fast, slow in PAIRS:
        raw = np.sign(ma[fast] - ma[slow])
        raw[:slow - 1] = 0.0                    # no signal until the slow average exists
        for side in SIDES:
            pos = raw if side == "both" else (np.maximum(raw, 0.0) if side == "long" else np.minimum(raw, 0.0))
            ret = np.zeros(len(r))
            ret[1:] = pos[:-1] * r[1:]
            cols.append(ret)
    return np.column_stack(cols)


def sharpe(m):
    sd = m.std(axis=0)
    safe = np.where(sd > 0, sd, 1.0)
    return np.where(sd > 0, m.mean(axis=0) / safe * np.sqrt(ANN), 0.0)


def pbo(m):
    """Probability of Backtest Overfitting by CSCV: share of IS/OOS splits where the IS winner ranks in the lower half OOS."""
    n = m.shape[1]
    nb = len(m) // S
    b = m[:S * nb].reshape(S, nb, n)
    s1, s2 = b.sum(axis=1), (b ** 2).sum(axis=1)          # S x N
    t1, t2 = s1.sum(axis=0), s2.sum(axis=0)
    cnt = (S // 2) * nb
    m_is = MASK @ s1 / cnt
    v_is = MASK @ s2 / cnt - m_is ** 2
    m_os = (t1 - MASK @ s1) / cnt
    v_os = (t2 - MASK @ s2) / cnt - m_os ** 2
    sr_is = m_is / np.sqrt(np.maximum(v_is, 1e-18))
    sr_os = m_os / np.sqrt(np.maximum(v_os, 1e-18))
    best = sr_is.argmax(axis=1)
    sel = sr_os[np.arange(len(sr_os)), best]
    omega = (sr_os <= sel[:, None]).sum(axis=1) / (n + 1)
    lam = np.log(omega / (1.0 - omega))
    return float((lam <= 0).mean())


def drift_path(rng, strength, n):
    """Slowly varying daily drift: AR(1) with persistence RHO and stationary sd = strength * VOL."""
    eta = rng.normal(0.0, strength * VOL * np.sqrt(1.0 - RHO ** 2), n)
    mu = np.zeros(n)
    mu[0] = rng.normal(0.0, strength * VOL)
    for t in range(1, n):
        mu[t] = RHO * mu[t - 1] + eta[t]
    return mu


def market(rng, strength, n=T):
    """Daily returns: noise, plus (if strength > 0) a slowly varying drift that a trend follower can in principle earn."""
    eps = rng.normal(0.0, VOL, n)
    if strength == 0.0:
        return eps
    mu = drift_path(rng, strength, n)
    r = eps.copy()
    r[1:] += mu[:-1]                                      # drift known at t-1 is earned at t
    return r


def overlap():
    """Mean absolute pairwise correlation of the settings' daily returns in the first pure-noise market."""
    m = strategy_matrix(market(np.random.default_rng(SEED), 0.0))
    m = m[:, m.std(axis=0) > 0]
    c = np.corrcoef(m.T)
    return float(np.mean(np.abs(c[~np.eye(len(c), dtype=bool)])))


def run(strength):
    rng = np.random.default_rng(SEED)
    k = SPLIT
    sr_in, sr_out, p = [], [], []
    for _ in range(N_MARKETS):
        m = strategy_matrix(market(rng, strength))
        a, o = sharpe(m[:k]), sharpe(m[k:])
        best = int(np.argmax(a))
        sr_in.append(a[best])
        sr_out.append(o[best])
        p.append(pbo(m))
    sr_in, sr_out, p = np.array(sr_in), np.array(sr_out), np.array(p)
    oracle = strength * np.sqrt(2.0 / np.pi) * np.sqrt(ANN)      # Sharpe of a trader who KNOWS the drift sign
    label = "pure noise" if strength == 0.0 else f"planted {strength:.2f}"
    print(f"{label:<14} {oracle:6.2f}   {np.median(sr_in):5.2f} {np.mean(sr_in > 1.0):6.0%}   "
          f"{np.median(sr_out):5.2f} {np.mean(sr_out > 0.0):6.0%}   {np.median(p):5.2f} {np.mean(p < 0.20):6.0%}")


if __name__ == "__main__":
    print(f"{len(PAIRS) * len(SIDES)} settings per market ({len(PAIRS)} crossovers x {len(SIDES)} sides), {T} daily bars "
          f"({SPLIT} in-sample + {T - SPLIT} hold-out), {N_MARKETS} simulated markets per row.\n")
    print(f"{'scenario':<14} {'oracle':>6}   {'IS Sharpe':>12}      {'hold-out Sharpe':>15}      {'PBO':>12}")
    print(f"{'':<14} {'Sharpe':>6}   {'median >1.0':>12}      {'median >0.0':>15}      {'median <0.20':>12}")
    for s in DRIFT_STRENGTHS:
        run(s)
    print("\nIS = in-sample (the part the optimiser saw); the winner is the setting with the best IS Sharpe.")
    print("oracle Sharpe = what a trader who always knew the sign of the planted drift would earn holding one unit:")
    print("a yardstick for how large the planted effect is, not a ceiling.")
    print(f"PBO: CSCV with {S} blocks, {len(COMBOS)} in-sample/out-of-sample splits per market.")
    print(f"The settings overlap heavily: mean absolute pairwise correlation of their daily returns is {overlap():.2f}")
    print(f"(first pure-noise market), so the {len(PAIRS) * len(SIDES)} is a nominal count; the number of independent tries is smaller.")
