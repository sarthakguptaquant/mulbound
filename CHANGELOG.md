# Changelog

All notable changes to mulbound are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [0.1.2] - 2026-12-19

### Added
- `CHANGELOG.md`, with the earlier releases recorded below.
- `CONTRIBUTING.md`: how to report a problem, propose a change and run the tests.
- `SUPPORT.md`: where to ask questions and how the project is maintained.
- A changelog link in the package metadata.

No code changes.

## [0.1.1] - 2026-12-14

### Fixed
- Corrected the note on arch in the README and docstrings. The standard
  backtests are in `arch.univariate` from version 9.0;
  `max_undetectable_understatement` is merged on arch's main branch
  ([PR 1015](https://github.com/bashtage/arch/pull/1015)) and is not yet in a
  tagged arch release.

No code changes.

## [0.1.0] - 2026-12-09

### Added
- `max_undetectable_understatement`: the largest fraction by which a VaR series
  could be scaled down, with the same returns, and still pass the selected
  backtests, found by an exact search over the breakpoints where the exception
  count changes.
- The backtests it selects among: `kupiec_pof`, `christoffersen_independence`,
  `christoffersen_cc` and `traffic_light`, plus `exception_flags`.
- Tests: reference values for the Kupiec and Christoffersen statistics, the
  Basel tables, a brute-force grid check of the search, and a parity check
  against a separate bisection solver when it is importable.
- Continuous integration on Python 3.10 to 3.13, publishing to PyPI on each
  GitHub release, `CITATION.cff` and a Zenodo DOI.

[0.1.2]: https://github.com/sarthakguptaquant/mulbound/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/sarthakguptaquant/mulbound/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/sarthakguptaquant/mulbound/releases/tag/v0.1.0
