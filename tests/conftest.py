import pytest

from pipeline.evaluation import scoring


@pytest.fixture(autouse=True)
def proportional_scoring(monkeypatch):
    """Most tests check the per-criterion arithmetic, so they run without the full-credit scale.
    Tests of the scale itself set scoring.FULL_CREDIT_AT again."""
    monkeypatch.setattr(scoring, "FULL_CREDIT_AT", 1.0)
