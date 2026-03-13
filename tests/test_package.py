"""Stage 1 smoke tests — verify the package is importable and well-formed."""

from __future__ import annotations

import importlib

import pytest

# ---------------------------------------------------------------------------
# Import smoke tests
# ---------------------------------------------------------------------------

EXPECTED_MODULES = [
    "fake_news_classifier",
    "fake_news_classifier._logging",
    "fake_news_classifier.exceptions",
    "fake_news_classifier.data",
    "fake_news_classifier.models",
    "fake_news_classifier.bias",
    "fake_news_classifier.serving",
]


@pytest.mark.parametrize("module_path", EXPECTED_MODULES)
def test_module_importable(module_path: str) -> None:
    """Every sub-package must be importable without side-effects."""
    mod = importlib.import_module(module_path)
    assert mod is not None


# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------


def test_version_string() -> None:
    import fake_news_classifier as fnc

    assert hasattr(fnc, "__version__")
    parts = fnc.__version__.split(".")
    assert len(parts) == 3, "Expected semver (major.minor.patch)"


# ---------------------------------------------------------------------------
# Logger utility
# ---------------------------------------------------------------------------


def test_get_logger_returns_configured_logger() -> None:
    from fake_news_classifier._logging import get_logger

    logger = get_logger("test.smoke")
    assert logger.name == "test.smoke"
    assert logger.handlers, "Logger should have at least one handler"


def test_get_logger_idempotent() -> None:
    """Calling get_logger twice for the same name must not double-attach handlers."""
    from fake_news_classifier._logging import get_logger

    logger_a = get_logger("test.idempotent")
    handler_count = len(logger_a.handlers)
    logger_b = get_logger("test.idempotent")
    assert logger_a is logger_b
    assert len(logger_b.handlers) == handler_count


# ---------------------------------------------------------------------------
# Exceptions hierarchy
# ---------------------------------------------------------------------------


def test_exception_hierarchy() -> None:
    from fake_news_classifier.exceptions import (
        ConfigurationError,
        DataError,
        FakeNewsClassifierError,
        ModelNotFoundError,
    )

    for exc_cls in (DataError, ModelNotFoundError, ConfigurationError):
        assert issubclass(exc_cls, FakeNewsClassifierError)


# ---------------------------------------------------------------------------
# Fixtures sanity (conftest)
# ---------------------------------------------------------------------------


def test_sample_df_schema(sample_df):  # type: ignore[no-untyped-def]
    assert set(sample_df.columns) == {"headline", "label"}
    assert sample_df["label"].isin([0, 1]).all()
    assert len(sample_df) == 8


def test_fixtures_split(real_headlines, fake_headlines):  # type: ignore[no-untyped-def]
    assert len(real_headlines) == 4
    assert len(fake_headlines) == 4
