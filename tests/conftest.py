"""Options for the test suite."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--digit-bound', choices=('current', 'new'), default='new',
        help='the digit-bound analysis format inference uses',
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption('--digit-bound') == 'current':
        from fpy2.analysis.digit_bound import DigitBoundInfer, symbolic
        symbolic.SymbolicDigitBound = DigitBoundInfer  # type: ignore[assignment, misc]
