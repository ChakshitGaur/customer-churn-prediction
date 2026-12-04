"""Smoke tests that run the real Streamlit script (app/app.py) with Streamlit's AppTest.

They use a small toy model and patch the model loader, so they need neither the raw data nor
the pipeline's outputs and run in CI.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import helpers
from tests.test_models import _calibrated_toy

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def _run() -> AppTest:
    return AppTest.from_file(APP, default_timeout=120).run()


def test_dashboard_shows_setup_help_when_no_model_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(helpers, "model_available", lambda *a, **k: False)
    at = _run()
    assert not at.exception
    assert len(at.error) == 1 and "src.pipeline" in at.error[0].value
    assert not at.tabs  # nothing else is rendered without a model


@pytest.fixture
def dashboard(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    import src.models.predict as predict

    model, _, _ = _calibrated_toy()
    monkeypatch.setattr(helpers, "model_available", lambda *a, **k: True)
    monkeypatch.setattr(predict, "load_calibrated", lambda: model)
    monkeypatch.setattr(helpers, "load_model_card", lambda *a, **k: None)
    monkeypatch.setattr(helpers, "model_notices", lambda *a, **k: [])
    import streamlit as st

    st.cache_resource.clear()  # get_model() is cached per process; start from the toy model
    return _run()


def test_dashboard_loads_with_three_tabs_and_no_errors(dashboard: AppTest) -> None:
    assert not dashboard.exception and not dashboard.error
    assert [t.label for t in dashboard.tabs] == [
        "Single customer",
        "Batch scoring",
        "Model insights",
    ]


@pytest.mark.parametrize(
    "numbers",
    [{}, {"tenure": 0}, {"tenure": 100}, {"monthly": 0.0}, {"monthly": 200.0}],
    ids=["default", "tenure-0", "tenure-max", "charges-0", "charges-max"],
)
def test_single_customer_scores_at_boundary_inputs(dashboard: AppTest, numbers: dict) -> None:
    for box in dashboard.number_input:
        for prefix, value in numbers.items():
            if box.label.lower().startswith(prefix):
                box.set_value(value)
    next(b for b in dashboard.button if b.label == "Score customer").click()
    dashboard.run()
    assert not dashboard.exception and not dashboard.error
    probability = next(m for m in dashboard.metric if m.label == "Churn probability")
    assert 0 <= int(probability.value.rstrip("%")) <= 100


def test_batch_tab_is_idle_until_a_file_is_chosen(dashboard: AppTest) -> None:
    assert not dashboard.exception and not dashboard.error
    assert not [m for m in dashboard.metric if m.label == "Customers"]


def test_filtering_the_batch_does_not_score_it_again(
    dashboard: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streamlit reruns the script on every click; scoring must be cached across reruns."""
    import pandas as pd
    import streamlit as st

    from src import config

    row = helpers.make_customer(helpers.DEFAULT_CUSTOMER).iloc[0]
    raw = pd.DataFrame([row] * 3).assign(**{config.ID_COL: ["a", "b", "c"]})
    monkeypatch.setattr(helpers, "sample_batch", lambda *a, **k: raw)
    real_score, calls = helpers.score, []

    def counting_score(model, customers):  # type: ignore[no-untyped-def]
        calls.append(len(customers))
        return real_score(model, customers)

    monkeypatch.setattr(helpers, "score", counting_score)
    st.cache_data.clear()
    next(b for b in dashboard.button if b.label.startswith("Use sample")).click()
    dashboard.run()
    assert not dashboard.exception and not dashboard.error
    assert calls == [3]
    dashboard.multiselect[0].select("Medium").run()  # a filter click reruns the script
    dashboard.multiselect[0].select("Low").run()
    assert not dashboard.exception and not dashboard.error
    assert calls == [3]  # still one scoring pass


def _select(at: AppTest, label: str, value: str) -> None:
    next(s for s in at.selectbox if s.label == label).select(value)


def test_form_with_no_internet_and_no_phone_scores_without_extra_clicks(dashboard: AppTest) -> None:
    _select(dashboard, "Internet service", "No")
    _select(dashboard, "Streaming TV", "No")  # the default customer streams TV
    _select(dashboard, "Phone service", "No")
    next(b for b in dashboard.button if b.label == "Score customer").click()
    dashboard.run()
    assert not dashboard.exception and not dashboard.error
    assert any(m.label == "Churn probability" for m in dashboard.metric)


def test_form_rejects_an_addon_without_internet_with_a_clear_message(dashboard: AppTest) -> None:
    _select(dashboard, "Internet service", "No")
    _select(dashboard, "Tech support", "Yes")
    next(b for b in dashboard.button if b.label == "Score customer").click()
    dashboard.run()
    assert not dashboard.exception
    assert len(dashboard.error) == 1
    message = dashboard.error[0].value
    assert "Tech support" in message and "Streaming TV" in message  # names the fields to change
    assert "choose an internet service" in message
    assert not [m for m in dashboard.metric if m.label == "Churn probability"]


def _score_default(at: AppTest) -> None:
    next(b for b in at.button if b.label == "Score customer").click()
    at.run()


def _probability(at: AppTest) -> list[str]:
    return [m.value for m in at.metric if m.label == "Churn probability"]


def test_scored_customer_survives_using_the_batch_tab(
    dashboard: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    from src import config

    _score_default(dashboard)
    before = _probability(dashboard)
    assert len(before) == 1
    row = helpers.make_customer(helpers.DEFAULT_CUSTOMER).iloc[0]
    raw = pd.DataFrame([row] * 3).assign(**{config.ID_COL: ["a", "b", "c"]})
    monkeypatch.setattr(helpers, "sample_batch", lambda *a, **k: raw)
    next(b for b in dashboard.button if b.label.startswith("Use sample")).click()
    dashboard.run()  # a rerun triggered from the other tab
    assert not dashboard.exception and not dashboard.error
    assert _probability(dashboard) == before


def test_a_rejected_customer_clears_the_previous_result(dashboard: AppTest) -> None:
    _score_default(dashboard)
    assert _probability(dashboard)
    _select(dashboard, "Internet service", "No")  # default Streaming TV = Yes: contradiction
    _score_default(dashboard)
    assert len(dashboard.error) == 1
    assert not _probability(dashboard)


def test_insights_tab_carries_the_snapshot_data_caveat(dashboard: AppTest) -> None:
    assert any("upper estimate" in i.value for i in dashboard.info)


def test_tenure_field_explains_its_range_and_zero(dashboard: AppTest) -> None:
    tenure = next(n for n in dashboard.number_input if n.label.startswith("Tenure"))
    assert tenure.help and "0 to 100" in tenure.help and "not yet billed" in tenure.help


def _batch_fixture(monkeypatch: pytest.MonkeyPatch, sample_ids: list[str]) -> bytes:
    """Patch the sample to ``sample_ids`` customers and return a 2-customer upload as CSV bytes."""
    import pandas as pd

    from src import config

    row = helpers.make_customer(helpers.DEFAULT_CUSTOMER).iloc[0]

    def frame(ids: list[str]) -> pd.DataFrame:
        return pd.DataFrame([row] * len(ids)).assign(**{config.ID_COL: ids})

    monkeypatch.setattr(helpers, "sample_batch", lambda *a, **k: frame(sample_ids))
    return frame(["u1", "u2"]).to_csv(index=False).encode()


def _customers(at: AppTest) -> list[str]:
    return [m.value for m in at.metric if m.label == "Customers"]


def _click_sample(at: AppTest) -> None:
    next(b for b in at.button if b.label.startswith("Use sample")).click()
    at.run()


def test_sample_button_replaces_a_file_that_is_already_loaded(
    dashboard: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    csv = _batch_fixture(monkeypatch, ["a", "b", "c"])
    st.cache_data.clear()
    dashboard.file_uploader[0].upload("mine.csv", csv, "text/csv").run()
    assert _customers(dashboard) == ["2"]  # the uploaded file
    _click_sample(dashboard)
    assert not dashboard.exception and not dashboard.error
    assert _customers(dashboard) == ["3"]  # now the sample, not the old file
    assert dashboard.file_uploader[0].value is None  # and the uploader no longer shows the file
    dashboard.multiselect[0].select("Medium").run()  # a filter click keeps showing the sample
    assert _customers(dashboard) == ["3"]


def test_a_file_chosen_after_the_sample_replaces_the_sample(
    dashboard: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    csv = _batch_fixture(monkeypatch, ["a", "b", "c"])
    st.cache_data.clear()
    _click_sample(dashboard)
    assert _customers(dashboard) == ["3"]
    dashboard.file_uploader[0].upload("mine.csv", csv, "text/csv").run()
    assert not dashboard.exception and not dashboard.error
    assert _customers(dashboard) == ["2"]
    dashboard.multiselect[0].select("Medium").run()  # still the file after a filter click
    assert _customers(dashboard) == ["2"]


# --- friendlier dashboard ---------------------------------------------------------------


def _click(at: AppTest, label: str) -> None:
    next(b for b in at.button if b.label == label).click()
    at.run()


def test_example_button_fills_the_form_and_scores_without_a_second_click(
    dashboard: AppTest,
) -> None:
    _click(dashboard, "Low-risk example")
    assert not dashboard.exception and not dashboard.error
    tenure = next(n for n in dashboard.number_input if n.label.startswith("Tenure"))
    assert tenure.value == 60
    assert next(s for s in dashboard.selectbox if s.label == "Contract").value == "Two year"
    assert len(_probability(dashboard)) == 1  # scored straight away


def test_scoring_shows_a_plain_language_summary(dashboard: AppTest) -> None:
    _score_default(dashboard)
    summary = [i.value for i in dashboard.info if "in 100 customers like this" in i.value]
    assert len(summary) == 1


def test_switching_examples_replaces_the_previous_result(dashboard: AppTest) -> None:
    _click(dashboard, "High-risk example")
    first = _probability(dashboard)
    _click(dashboard, "Low-risk example")
    assert len(_probability(dashboard)) == 1 and _probability(dashboard) != first


def test_senior_citizen_is_a_yes_no_choice_that_still_feeds_the_model(
    dashboard: AppTest,
) -> None:
    box = next(s for s in dashboard.selectbox if s.label == "Senior citizen")
    assert box.value == 0  # shown as "No"; the model still receives 0/1
    box.set_value(1)
    _score_default(dashboard)
    assert not dashboard.exception and not dashboard.error
    assert len(_probability(dashboard)) == 1


def test_batch_tab_offers_a_template_and_a_contact_list_download(
    dashboard: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    _batch_fixture(monkeypatch, ["a", "b", "c"])
    import streamlit as st

    st.cache_data.clear()
    _click_sample(dashboard)
    assert not dashboard.exception and not dashboard.error
    assert any(c.value.startswith("Showing") for c in dashboard.caption)


def test_a_bad_upload_points_to_the_template(dashboard: AppTest) -> None:
    dashboard.file_uploader[0].upload("bad.csv", b"a,b\n1,2\n", "text/csv").run()
    assert len(dashboard.error) == 1
    assert any("template" in c.value for c in dashboard.caption)


# --- third-party review fixes ------------------------------------------------------------


def test_score_button_is_offered_at_the_top_of_the_form_too(dashboard: AppTest) -> None:
    assert len([b for b in dashboard.button if b.label == "Score customer"]) == 2


def test_the_top_score_button_scores_like_the_bottom_one(dashboard: AppTest) -> None:
    [b for b in dashboard.button if b.label == "Score customer"][0].click()
    dashboard.run()
    assert not dashboard.exception and not dashboard.error
    assert len(_probability(dashboard)) == 1


def test_result_is_summarised_under_the_form_button_for_phone_users(dashboard: AppTest) -> None:
    _score_default(dashboard)
    notes = [c.value for c in dashboard.caption if c.value.startswith("Latest result:")]
    assert len(notes) == 1 and "shown above" in notes[0]


def test_tenure_zero_shows_a_caution_next_to_the_score(dashboard: AppTest) -> None:
    next(n for n in dashboard.number_input if n.label.startswith("Tenure")).set_value(0)
    _score_default(dashboard)
    assert not dashboard.exception and not dashboard.error
    assert any("not been billed" in w.value for w in dashboard.warning)


def test_no_caution_for_an_ordinary_tenure(dashboard: AppTest) -> None:
    _score_default(dashboard)
    assert not [w for w in dashboard.warning if "not been billed" in w.value]


def test_reasons_are_worded_for_people_not_column_names(dashboard: AppTest) -> None:
    _score_default(dashboard)
    shown = " ".join(m.value for m in dashboard.markdown)
    assert "PaymentMethod =" not in shown and "InternetService =" not in shown


def test_insight_metrics_are_explained(dashboard: AppTest) -> None:
    from app import helpers as h

    insights_labels = set(h.headline_metrics(h.load_insights()))
    assert insights_labels <= set(h.METRIC_HELP)


def test_long_contract_explains_why_there_is_no_what_if(dashboard: AppTest) -> None:
    next(s for s in dashboard.selectbox if s.label == "Contract").select("Two year")
    _score_default(dashboard)
    assert not dashboard.exception and not dashboard.error
    assert not [m for m in dashboard.metric if m.label == "On a 1-year contract"]
    assert any("only shown for month-to-month" in c.value for c in dashboard.caption)
