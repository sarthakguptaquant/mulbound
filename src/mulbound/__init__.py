"""mulbound: maximum undetectable understatement (MUL) of VaR backtests.

How far can a VaR model understate risk and still pass the standard backtests?
This package is a small reference implementation of that measure.

The canonical, maintained implementation of the VaR backtests (Kupiec,
Christoffersen, Basel traffic light) is ``arch.univariate`` in the arch package
from version 9.0 (Sheppard and contributors, https://github.com/bashtage/arch).
``max_undetectable_understatement`` is merged on arch's main branch (PR 1015)
and is not yet in a tagged arch release. Use and cite arch for production work; ``mulbound`` is for citation of the method and for
standalone reproduction with numpy and scipy only.
"""

from .mul import max_undetectable_understatement
from .result import BacktestStat, MULResult, TrafficLight
from .tests import (
    christoffersen_cc,
    christoffersen_independence,
    exception_flags,
    kupiec_pof,
    traffic_light,
)

__version__ = "0.1.1"
__author__ = "Sarthak Gupta"

__all__ = [
    "BacktestStat",
    "MULResult",
    "TrafficLight",
    "christoffersen_cc",
    "christoffersen_independence",
    "exception_flags",
    "kupiec_pof",
    "max_undetectable_understatement",
    "traffic_light",
]
