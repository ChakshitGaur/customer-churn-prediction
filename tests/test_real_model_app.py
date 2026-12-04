"""Scoring with the real trained model through the app's own code path.

The dashboard tests use a toy model. This one uses the model written by ``python -m
src.pipeline`` and the real dataset, so a regression that only shows on real data (for example
an encoder meeting a category it never saw) is caught. It skips itself when either is missing,
so ordinary CI is unaffected; the weekly real-data workflow runs it after the pipeline.
"""

from __future__ import annotations

import warnings

import pytest

from src import config

pytestmark = pytest.mark.skipif(
    not (
        config.RAW_DATA_FILE.exists() and (config.MODELS_DIR / "calibrated_model.joblib").exists()
    ),
    reason="needs the real dataset and a trained model (run the pipeline first)",
)


def test_real_model_scores_every_customer_group_without_warnings() -> None:
    from app import helpers
    from src.data.load import load_raw
    from src.models.predict import load_calibrated

    raw = load_raw()
    # Include the awkward groups: no internet, no phone, and brand-new customers.
    subset = raw[
        (raw["InternetService"] == "No") | (raw["PhoneService"] == "No") | (raw["tenure"] == 0)
    ]
    assert len(subset) > 100
    model = load_calibrated()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # e.g. sklearn "unknown categories"
        out = helpers.score(model, helpers.prepare_batch(subset))
    assert len(out) == len(subset)
    assert out["churn_probability"].between(0, 1).all()
    assert set(out["risk_tier"]) <= {"High", "Medium", "Low"}
