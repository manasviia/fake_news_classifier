"""Project-wide custom exceptions."""

from __future__ import annotations


class FakeNewsClassifierError(Exception):
    """Base exception for all project errors."""


class DataError(FakeNewsClassifierError):
    """Raised when input data is malformed or missing required columns."""


class ModelNotFoundError(FakeNewsClassifierError):
    """Raised when a model artefact cannot be located on disk."""


class ConfigurationError(FakeNewsClassifierError):
    """Raised when a Hydra/OmegaConf config is invalid."""
