"""Options for the test suite."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--digit-bound', choices=('current', 'new'), default='current',
        help='the digit-bound analysis format inference uses',
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption('--digit-bound') == 'new':
        import fpy2.analysis.format_infer.analysis as format_infer
        from fpy2.analysis.digit_bound.symbolic import SymbolicDigitBound
        format_infer.DigitBoundInfer = SymbolicDigitBound  # type: ignore[assignment, misc]
