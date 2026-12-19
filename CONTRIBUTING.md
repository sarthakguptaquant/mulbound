# Contributing to mulbound

Thank you for taking an interest. mulbound is small on purpose: one measure of
how much a VaR series could be understated and still pass standard backtests,
with the tests it needs and nothing else. Contributions that keep it that way
are welcome.

## Reporting a problem

Open an issue at <https://github.com/sarthakguptaquant/mulbound/issues> with:

- the mulbound, numpy, scipy and Python versions;
- a short, self-contained example that reproduces the problem, using synthetic
  data if your own data cannot be shared;
- what you expected and what you got.

A wrong number is the most useful report there is. If a result disagrees with
another implementation (for example `arch.univariate`), please include both.

## Proposing a change

For anything beyond a typo, open an issue first so the approach can be agreed
before you write code. Then:

1. Fork the repository and create a branch.
2. Make the change with tests. New statistics need reference values from an
   independent source; changes to the search need the brute-force check in
   `tests/test_brute_force.py` to keep passing.
3. Run the test suite (below) and open a pull request that says what changed
   and why.

## Running the tests

```
uv run --with pytest --with numpy --with scipy --python 3.12 pytest
```

or, in an environment with numpy, scipy and pytest installed:

```
pip install -e . --no-deps
pytest -q
```

Continuous integration runs the same tests on Python 3.10 to 3.13.

## Scope

The standard backtests themselves are maintained in
[arch](https://github.com/bashtage/arch). Improvements to those tests are best
proposed there; mulbound keeps its own copies only so the measure can be
reproduced with numpy and scipy alone.

## Conduct

Be courteous and specific, and assume good faith. The maintainer may close
issues or pull requests that do not follow this.
