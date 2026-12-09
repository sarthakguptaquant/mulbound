"""Parity with the research engine gaming_oracle.solver (skipped if absent).

The engine finds the largest uniform shrink by bisection and assumes a
downward-closed pass region. With refinement off and the same four gates at
99% coverage, 250-day window, it should agree with the exact breakpoint search
wherever the pass region is downward closed.
"""

import os
import sys

import numpy as np
import pytest
from scipy import stats

from mulbound import max_undetectable_understatement

ORACLE = os.environ.get(
    "GAMING_ORACLE_PATH", ""
)
if os.path.isdir(ORACLE) and ORACLE not in sys.path:
    sys.path.append(ORACLE)

try:
    from gaming_oracle import gates as oracle_gates
    from gaming_oracle.solver import solve
except Exception:  # pragma: no cover
    oracle_gates = None
    solve = None

pytestmark = pytest.mark.skipif(solve is None, reason="gaming_oracle not importable")


def _data(seed, n=250):
    rng = np.random.default_rng(seed)
    sigma = np.exp(0.2 * rng.standard_normal(n)) * 0.01
    ret = sigma * rng.standard_normal(n)
    var = 1.3 * -stats.norm.ppf(0.01) * sigma
    return ret, var


@pytest.mark.parametrize("seed", range(10))
def test_matches_bisection_solver(seed):
    ret, var = _data(seed)
    out = solve(
        var, ret, panel=oracle_gates.PANEL_REGULATORY, alpha=0.01, level=0.95,
        refine=False,
    )
    res = max_undetectable_understatement(
        ret, var, tail_prob=0.01, skip_conservative=False, window=250
    )
    assert res.passes == (out.shrink > 0.0 or out.passed_all)
    if res.passes:
        # the bisection lands at the first rejected scaling from above, which
        # is the same boundary as the exact search when the region is monotone
        assert out.shrink == pytest.approx(res.understatement, abs=1e-9)
