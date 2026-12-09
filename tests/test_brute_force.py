"""Brute-force check of the exact breakpoint search against a dense scaling grid."""

import numpy as np
import pytest
from scipy import stats

from mulbound import (
    christoffersen_cc,
    christoffersen_independence,
    kupiec_pof,
    max_undetectable_understatement,
    traffic_light,
)


def passes_all(ret, var, scale, p, size=0.05, window=250):
    """Joint pass of the four tests at one scaling, with the conservative skip."""
    scaled = scale * var
    hits = -ret > scaled
    too_few = hits.mean() < p
    ind = christoffersen_independence(ret, scaled)
    ok = ind.pvalue > size
    if not too_few:
        ok &= kupiec_pof(ret, scaled, p).pvalue > size
        ok &= christoffersen_cc(ret, scaled, p).pvalue > size
    else:
        ok &= stats.chi2.sf(ind.statistic, 2) > size
    ok &= traffic_light(ret, scaled, p, window).zone == "green" or hits[-window:].sum() == 0
    return bool(ok)


def simulate(seed, n=500, p=0.05, margin=1.15):
    rng = np.random.default_rng(seed)
    sigma = np.exp(0.2 * rng.standard_normal(n))
    ret = sigma * rng.standard_normal(n) * 0.01
    var = margin * -stats.norm.ppf(p) * sigma * 0.01
    return ret, var


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("p", [0.05, 0.01])
def test_limit_matches_dense_grid(seed, p):
    ret, var = simulate(seed, p=p)
    res = max_undetectable_understatement(ret, var, tail_prob=p)
    if not res.passes:
        assert all(
            not passes_all(ret, var, 1.0, p) for _ in range(1)
        )
        return
    scale = 1.0 - res.understatement
    # every scaling from the reported VaR down to the limit passes
    for s in np.linspace(scale, 1.0, 400):
        assert passes_all(ret, var, s, p)
    # just below the limit it fails (unless the VaR can be scaled to zero)
    if res.understatement < 1.0:
        assert not passes_all(ret, var, scale - 1e-9, p)
