"""Shared pytest fixtures — available to every test file automatically."""

from __future__ import annotations

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Tiny in-memory dataset so tests never hit the real CSV
# ---------------------------------------------------------------------------

SAMPLE_HEADLINES = [
    ("Scientists confirm climate change is accelerating", 0),
    ("SHOCKING: Moon landing was faked by NASA insiders!", 1),
    ("Fed raises interest rates by 25 basis points", 0),
    ("Celebrity eats only unicorn tears — doctors stunned", 1),
    ("Senate passes infrastructure bill with bipartisan support", 0),
    ("Doctors HATE this one weird trick for immortality", 1),
    ("GDP grew 2.4% in Q2, beating analyst expectations", 0),
    ("Aliens endorse local politician, sources say", 1),
]


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """Return an 8-row DataFrame matching the project's expected schema."""
    headlines, labels = zip(*SAMPLE_HEADLINES, strict=False)
    return pd.DataFrame({"headline": list(headlines), "label": list(labels)})


@pytest.fixture()
def real_headlines(sample_df: pd.DataFrame) -> list[str]:
    return sample_df.loc[sample_df["label"] == 0, "headline"].tolist()


@pytest.fixture()
def fake_headlines(sample_df: pd.DataFrame) -> list[str]:
    return sample_df.loc[sample_df["label"] == 1, "headline"].tolist()
