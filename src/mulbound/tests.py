"""Backtests of Value-at-Risk (VaR) forecasts.

VaR is a positive loss, and an observation is an exception if the loss exceeds
the VaR, ``-returns > var``. ``tail_prob`` is the probability of an exception
the VaR is designed for: 0.05 for a 95% VaR, 0.01 for a 99% VaR.

These tests are standard and are not new. The canonical, maintained home of
these backtests is ``arch.univariate`` in the arch package (version 9.0 and
later), by Kevin Sheppard and contributors, which is what to use in production
(Sheppard, K. arch: Python package for ARCH models,
https://github.com/bashtage/arch). This module exists so that
:func:`mulbound.max_undetectable_understatement` is self-contained and
reproducible.

References
----------
Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
measurement models. The Journal of Derivatives, 3(2), 73-84.

Christoffersen, P. F. (1998). Evaluating interval forecasts. International
Economic Review, 39(4), 841-862.

Basel Committee on Banking Supervision (1996). Supervisory framework for the
use of "backtesting" in conjunction with the internal models approach to
market risk capital requirements.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import xlogy

from .result import BacktestStat, TrafficLight

__all__ = [
    "christoffersen_cc",
    "christoffersen_independence",
    "exception_flags",
    "kupiec_pof",
    "traffic_light",
]

YELLOW_PROBABILITY = 0.95
RED_PROBABILITY = 0.9999


def check_prob(name: str, value: float, lower: float, upper: float, upper_closed: bool):
    """Validate a probability-like float in (lower, upper) or (lower, upper]."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number; got {value!r} ({type(value).__name__})")
    value = float(value)
    ok = np.isfinite(value) and value > lower and (value <= upper if upper_closed else value < upper)
    if not ok:
        bracket = "]" if upper_closed else ")"
        raise ValueError(
            f"{name} must be a finite float in ({lower:g}, {upper:g}{bracket}; got {value:g}"
        )
    return value


def check_window(window) -> int:
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise TypeError(f"window must be an integer; got {window!r} ({type(window).__name__})")
    if window < 1:
        raise ValueError(f"window must be a positive integer; got {window}")
    return int(window)


def as_series(name: str, x) -> np.ndarray:
    """A 1-d float array of finite values."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1-d array; got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def align(returns, var) -> tuple[np.ndarray, np.ndarray]:
    """Validate and match returns and var by position."""
    ret = as_series("returns", returns)
    var_arr = as_series("var", var)
    if ret.shape[0] != var_arr.shape[0]:
        raise ValueError(
            f"var must have the same length as returns ({ret.shape[0]}); "
            f"got length {var_arr.shape[0]}"
        )
    return ret, var_arr


def _flags(returns, var, min_obs: int) -> np.ndarray:
    ret, var_arr = align(returns, var)
    if ret.shape[0] < min_obs:
        raise ValueError(
            f"at least {min_obs} observation{'' if min_obs == 1 else 's'} required; "
            f"got {ret.shape[0]}"
        )
    return -ret > var_arr


def lr_pof(exceptions: int, nobs: int, p: float) -> float:
    """Kupiec likelihood ratio, with 0 log 0 = 0."""
    x = float(exceptions)
    n = float(nobs)
    stat = 2.0 * (xlogy(x, x / (n * p)) + xlogy(n - x, (n - x) / (n * (1.0 - p))))
    return max(float(stat), 0.0)


def lr_independence(hits: np.ndarray) -> float:
    """Christoffersen first-order Markov independence likelihood ratio."""
    prev, cur = hits[:-1], hits[1:]
    n11 = float(np.sum(prev & cur))
    n10 = float(np.sum(prev & ~cur))
    n01 = float(np.sum(~prev & cur))
    n00 = float(np.sum(~prev & ~cur))
    from_clear = n00 + n01
    from_exc = n10 + n11
    pooled = (n01 + n11) / (from_clear + from_exc)
    pi01 = n01 / from_clear if from_clear > 0.0 else 0.0
    pi11 = n11 / from_exc if from_exc > 0.0 else 0.0
    markov = (
        xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11)
    )
    iid = xlogy(n00 + n10, 1.0 - pooled) + xlogy(n01 + n11, pooled)
    return max(float(2.0 * (markov - iid)), 0.0)


def exception_flags(returns, var) -> np.ndarray:
    """Boolean array that is True where the loss exceeds the VaR.

    ``returns`` and ``var`` are 1-d, finite and matched by position (a pandas
    Series is converted without index alignment). A loss equal to the VaR is
    not an exception.
    """
    return _flags(returns, var, 1)


def kupiec_pof(returns, var, tail_prob: float = 0.05) -> BacktestStat:
    """Kupiec (1995) proportion-of-failures test of coverage.

    Two-sided: too few exceptions reject as well as too many. The statistic is
    asymptotically chi-squared with one degree of freedom.
    """
    p = check_prob("tail_prob", tail_prob, 0.0, 0.5, True)
    hits = _flags(returns, var, 1)
    stat = lr_pof(int(hits.sum()), hits.shape[0], p)
    return BacktestStat(
        stat,
        float(stats.chi2.sf(stat, 1)),
        1,
        "Kupiec proportion of failures",
        f"The probability of an exception is {p:g}.",
    )


def christoffersen_independence(returns, var) -> BacktestStat:
    """Christoffersen (1998) test that exceptions are independent over time.

    Against a first-order Markov chain, conditioning on the first observation.
    Needs at least 2 observations.
    """
    hits = _flags(returns, var, 2)
    stat = lr_independence(hits)
    return BacktestStat(
        stat,
        float(stats.chi2.sf(stat, 1)),
        1,
        "Christoffersen independence",
        "Exceptions are independent over time.",
    )


def christoffersen_cc(returns, var, tail_prob: float = 0.05) -> BacktestStat:
    """Christoffersen (1998) conditional coverage: Kupiec plus independence.

    Asymptotically chi-squared with two degrees of freedom.
    """
    p = check_prob("tail_prob", tail_prob, 0.0, 0.5, True)
    hits = _flags(returns, var, 2)
    stat = lr_pof(int(hits.sum()), hits.shape[0], p) + lr_independence(hits)
    return BacktestStat(
        stat,
        float(stats.chi2.sf(stat, 2)),
        2,
        "Christoffersen conditional coverage",
        f"Exceptions are independent and have probability {p:g}.",
    )


def traffic_light(returns, var, tail_prob: float = 0.01, window: int = 250) -> TrafficLight:
    """Basel traffic light zone of the exceptions in the last ``window`` days.

    With a binomial count, the zone is green below cumulative probability 95%,
    yellow from 95% to below 99.99%, and red beyond. For 250 observations and
    ``tail_prob=0.01`` this gives green for 0 to 4, yellow for 5 to 9 and red
    for 10 or more exceptions. A series with no exception is always green.
    """
    p = check_prob("tail_prob", tail_prob, 0.0, 0.5, True)
    window = check_window(window)
    hits = _flags(returns, var, 1)
    if window > hits.shape[0]:
        raise ValueError(
            f"window must be no larger than the number of observations "
            f"({hits.shape[0]}); got {window}"
        )
    count = int(hits[-window:].sum())
    prob = float(stats.binom.cdf(count, window, p))
    if count == 0 or prob < YELLOW_PROBABILITY:
        zone = "green"
    elif prob < RED_PROBABILITY:
        zone = "yellow"
    else:
        zone = "red"
    return TrafficLight(
        zone, count, prob, float(stats.binom.sf(count - 1, window, p)), window, p
    )
