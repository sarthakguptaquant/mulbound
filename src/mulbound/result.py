"""Result containers. All are frozen dataclasses."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["BacktestStat", "MULResult", "TrafficLight"]


@dataclass(frozen=True)
class BacktestStat:
    """A likelihood-ratio backtest statistic and its p-value.

    Attributes
    ----------
    statistic : float
        The likelihood-ratio statistic, asymptotically chi-squared under the null.
    pvalue : float
        The upper-tail chi-squared probability of ``statistic``.
    df : int
        Degrees of freedom of the reference chi-squared distribution.
    name : str
        Name of the test.
    null : str
        The null hypothesis, in words.
    """

    statistic: float
    pvalue: float
    df: int
    name: str
    null: str

    def rejects(self, size: float = 0.05) -> bool:
        """True if the null is rejected at ``size`` (p-value at most ``size``)."""
        return self.pvalue <= size


@dataclass(frozen=True)
class TrafficLight:
    """Basel traffic light zone of the exceptions in a window.

    Attributes
    ----------
    zone : {"green", "yellow", "red"}
        The zone of the number of exceptions.
    exceptions : int
        The number of exceptions in the window.
    probability : float
        Binomial probability of ``exceptions`` or fewer if the exception
        probability is ``tail_prob``.
    type1_error : float
        Binomial probability of ``exceptions`` or more.
    window : int
        Number of observations in the window.
    tail_prob : float
        The exception probability the VaR is designed for.
    """

    zone: str
    exceptions: int
    probability: float
    type1_error: float
    window: int
    tail_prob: float


@dataclass(frozen=True)
class MULResult:
    """Result of :func:`mulbound.max_undetectable_understatement`.

    Attributes
    ----------
    understatement : float
        The largest fraction by which the VaR series could be scaled down such
        that it, and every smaller scaling down, passes every selected test.
        NaN if the reported VaR does not pass.
    exceptions : int
        Number of exceptions of the reported VaR.
    extra_exceptions : int
        Additional exceptions at the limit, beyond ``exceptions``.
    binding : tuple of str
        Tests that reject the first scaling beyond the limit. Empty if the VaR
        can be scaled to zero, or if the reported VaR does not pass.
    passes : bool
        Whether the reported VaR passes every selected test.
    failed : tuple of str
        Tests that reject the reported VaR. Empty if ``passes``.
    nobs : int
        Number of observations.
    tail_prob : float
        The exception probability the VaR is designed for.
    """

    understatement: float
    exceptions: int
    extra_exceptions: int
    binding: tuple[str, ...]
    passes: bool
    failed: tuple[str, ...]
    nobs: int
    tail_prob: float
