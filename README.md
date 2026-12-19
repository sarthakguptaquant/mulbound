# mulbound

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24996393.svg)](https://doi.org/10.5281/zenodo.24996393)

A small reference implementation of the maximum undetectable understatement
(MUL) of Value-at-Risk (VaR) backtests, by Sarthak Gupta.

## What the measure is

A passing backtest says a VaR series was not rejected. It does not say how
close it came. MUL asks a concrete question: with the same realized returns,
by what fraction could the whole VaR series have been scaled down and still
pass the selected tests? The answer is the largest `s` such that `(1 - s) * VaR`,
and every scaling between it and the reported VaR, is not rejected by the
Kupiec proportion-of-failures test, the Christoffersen independence and
conditional coverage tests, and the Basel traffic light.

## Usage

```python
import numpy as np
from scipy import stats
from mulbound import max_undetectable_understatement

rng = np.random.default_rng(0)
sigma = np.exp(0.2 * rng.standard_normal(750)) * 0.01   # synthetic volatility
returns = sigma * rng.standard_normal(750)
var = 1.2 * -stats.norm.ppf(0.01) * sigma                # a 99% VaR, positive losses

res = max_undetectable_understatement(returns, var, tail_prob=0.01)
res.passes            # True if the reported VaR passes every selected test
res.understatement    # largest undetectable fraction, in [0, 1]
res.binding           # tests that reject just beyond the limit
res.extra_exceptions  # exceptions the limit would add
```

VaR is a positive loss. An observation is an exception if `-returns > var`.
`tail_prob` is the exception probability: 0.05 for a 95% VaR, 0.01 for 99%.
The individual tests (`kupiec_pof`, `christoffersen_independence`,
`christoffersen_cc`, `traffic_light`) are exported as well. Inputs are matched
by position; pandas indices are not aligned.

## Exact breakpoint search

The exception set of `(1 - s) * var` changes only at the breakpoints
`s = 1 - (-r_t / var_t)`. The search evaluates the tests once at each distinct
breakpoint, scanning from the reported VaR toward larger `s`, and stops at the
first rejected scaling. This is exact for proportional scalings and needs no
optimizer. The independence tests are not monotone in `s`, so a larger scaling
past the first rejection can pass again. It is not reported.

By default the coverage part of a test is set aside when the exception rate is
below `tail_prob` (`skip_conservative=True`), because too few exceptions do not
show an understated VaR.

## Caveat: a lower bound

The result is a lower bound on what an arbitrary series could hide. A series
that understates the VaR on some days and overstates it on others can produce
the same or fewer exceptions than a proportional scaling, and so can be harder
to detect than this number suggests.

## Related: arch.univariate.backtest

The standard backtests are in `arch.univariate` in the
[arch](https://github.com/bashtage/arch) package from version 9.0.
`max_undetectable_understatement` is merged on arch's main branch
([PR 1015](https://github.com/bashtage/arch/pull/1015)) and is not yet in a
tagged arch release. Use and cite arch for production work. This package exists so the method can be
cited and reproduced with numpy and scipy only.

## Install

```
pip install mulbound
```

## Tests

```
uv run --with pytest --with numpy --with scipy --python 3.12 pytest
```

The tests include reference values for the Kupiec and Christoffersen
statistics, the Basel tables, a brute-force grid check of the search, and a
parity check against a separate bisection solver when it is importable.

## Citation

If you use mulbound, please cite it (see `CITATION.cff`; DOI
[10.5281/zenodo.24996393](https://doi.org/10.5281/zenodo.24996393)).

Author: Sarthak Gupta, [sarthakgpt.com](https://sarthakgpt.com),
ORCID [0009-0001-0028-0028](https://orcid.org/0009-0001-0028-0028).

## Contributing

See `CONTRIBUTING.md` for how to report a problem or propose a change, and
`SUPPORT.md` for questions. Changes are listed in `CHANGELOG.md`.

## License

MIT. See `LICENSE`.
