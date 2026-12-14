"""Maximum undetectable understatement (MUL) of a VaR series."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats

from .result import MULResult
from .tests import (
    YELLOW_PROBABILITY,
    align,
    check_prob,
    check_window,
    lr_independence,
    lr_pof,
)

__all__ = ["max_undetectable_understatement"]

TESTS = (
    "kupiec_pof",
    "christoffersen_independence",
    "christoffersen_cc",
    "traffic_light",
)


def max_undetectable_understatement(
    returns,
    var,
    tail_prob: float = 0.05,
    test_size: float = 0.05,
    tests: Sequence[str] = TESTS,
    skip_conservative: bool = True,
    window: int = 250,
) -> MULResult:
    r"""Largest fraction by which a VaR series could be scaled down and still pass.

    A passing backtest says a VaR was not rejected, not how close it came. This
    finds the largest ``s`` such that the series ``(1 - s) * var``, and every
    scaling between it and ``var``, is not rejected by the selected tests, with
    the same returns.

    The backtests themselves are standard. Their canonical, maintained
    implementation is ``arch.univariate`` in arch (>= 9.0, Sheppard and
    contributors, https://github.com/bashtage/arch). This function is merged
    on arch's main branch (PR 1015) and is not yet in a tagged arch release.
    Cite arch for the backtests.

    Parameters
    ----------
    returns : array_like
        Realized returns, 1-d and finite.
    var : array_like
        VaR forecasts as positive losses, 1-d, finite and strictly positive,
        matched to ``returns`` by position.
    tail_prob : float, default 0.05
        Exception probability the VaR is designed for, in (0, 0.5].
    test_size : float, default 0.05
        Size of the Kupiec and Christoffersen tests, in (0, 1). A test rejects
        when its p-value is at most ``test_size``.
    tests : sequence of str
        Subset of ``"kupiec_pof"``, ``"christoffersen_independence"``,
        ``"christoffersen_cc"`` and ``"traffic_light"``. All four by default.
    skip_conservative : bool, default True
        If True, the coverage part of a test is set aside when the exception
        rate is below ``tail_prob``, since too few exceptions do not show an
        understated VaR. For ``christoffersen_cc`` the independence statistic
        alone is compared with chi-squared(2). ``christoffersen_independence``
        and ``traffic_light`` are unaffected.
    window : int, default 250
        Window of ``traffic_light``, used only if it is selected.

    Returns
    -------
    MULResult

    Notes
    -----
    The exception set of ``(1 - s) * var`` changes only at the breakpoints
    ``s = 1 - (-r_t / var_t)``, so the tests are evaluated once at each distinct
    breakpoint. The search is exact for proportional scalings and needs no
    optimizer. It scans from ``s = 0`` toward larger ``s`` and stops at the
    first rejected scaling. The independence tests are not monotone in ``s``,
    so a larger scaling past that point can pass again; it is not reported.

    The result is a lower bound on what an arbitrary series could hide. A series
    that understates the VaR on some days and overstates it on others can
    produce the same or fewer exceptions than a proportional scaling, and so be
    harder to detect.
    """
    p = check_prob("tail_prob", tail_prob, 0.0, 0.5, True)
    size = check_prob("test_size", test_size, 0.0, 1.0, False)
    window = check_window(window)
    if not isinstance(skip_conservative, (bool, np.bool_)):
        raise TypeError(
            f"skip_conservative must be a bool; got {skip_conservative!r} "
            f"({type(skip_conservative).__name__})"
        )
    if isinstance(tests, str):
        raise TypeError(f"tests must be a sequence of str, not a single str; got {tests!r}")
    tests_seq = list(tests)
    if not tests_seq:
        raise ValueError(f"tests must be a non-empty sequence drawn from {TESTS}")
    for t in tests_seq:
        if t not in TESTS:
            raise ValueError(f"tests must be one of {TESTS}; got {t!r}")
    selected = frozenset(tests_seq)
    use_ind = "christoffersen_independence" in selected
    use_cc = "christoffersen_cc" in selected

    ret, var_arr = align(returns, var)
    nobs = ret.shape[0]
    if (use_ind or use_cc) and nobs < 2:
        raise ValueError(f"at least 2 observations required; got {nobs}")
    if not np.all(var_arr > 0.0):
        raise ValueError(
            "var must be strictly positive to compute a proportional "
            f"understatement; got a minimum of {float(var_arr.min()):g}"
        )
    if "traffic_light" in selected and window > nobs:
        raise ValueError(
            f"window must be no larger than the number of observations ({nobs}); "
            f"got {window}"
        )

    def rejects(stat: float, df: int) -> bool:
        return bool(stats.chi2.sf(stat, df) <= size)

    def gate(hits: np.ndarray) -> tuple[str, ...]:
        failed_now = []
        count = int(hits.sum())
        skip_cov = skip_conservative and (count / nobs) < p
        lr_uc = 0.0 if skip_cov else lr_pof(count, nobs, p)
        if "kupiec_pof" in selected and not skip_cov and rejects(lr_uc, 1):
            failed_now.append("kupiec_pof")
        if use_ind or use_cc:
            lr_ind = lr_independence(hits)
            if use_ind and rejects(lr_ind, 1):
                failed_now.append("christoffersen_independence")
            if use_cc and rejects(lr_uc + lr_ind, 2):
                failed_now.append("christoffersen_cc")
        if "traffic_light" in selected:
            wc = int(hits[-window:].sum())
            if wc > 0 and float(stats.binom.cdf(wc, window, p)) >= YELLOW_PROBABILITY:
                failed_now.append("traffic_light")
        return tuple(t for t in TESTS if t in failed_now)

    hits0 = -ret > var_arr
    n_reported = int(hits0.sum())
    failed = gate(hits0)
    if failed:
        return MULResult(float("nan"), n_reported, 0, (), False, failed, nobs, p)

    # Scaling 1 - s makes observation t an exception when ratio_t > 1 - s. The
    # exception set is constant between consecutive breakpoints.
    ratio = -ret / var_arr
    breakpoints = np.unique(ratio[(ratio > 0.0) & (ratio < 1.0)])
    candidates = np.concatenate(([0.0], breakpoints))[::-1]
    first_fail = next((i for i, thr in enumerate(candidates) if gate(ratio > thr)), None)
    binding: tuple[str, ...] = ()
    if first_fail is None:
        limit = 0.0
    else:
        binding = gate(ratio > candidates[first_fail])
        limit = 1.0 if first_fail == 0 else float(candidates[first_fail - 1])
    hits_limit = ratio > limit if limit < 1.0 else hits0
    return MULResult(
        1.0 - limit,
        n_reported,
        int(hits_limit.sum()) - n_reported,
        binding,
        True,
        (),
        nobs,
        p,
    )
