"""Streamlit dashboard for the churn model.

Run from the project root:  python -m streamlit run app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` and `app` importable

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import helpers  # noqa: E402
from src.data.clean import clean  # noqa: E402
from src.models.monitor import (  # noqa: E402
    MIN_DRIFT_ROWS,
    PSI_MAJOR,
    PSI_MODERATE,
    drift_report,
)
from src.models.predict import load_calibrated  # noqa: E402

st.set_page_config(page_title="Churn Risk Dashboard", page_icon="📉", layout="wide")

TIER_COLORS = {"High": "#d64545", "Medium": "#e0a030", "Low": "#3a8f5c"}


@st.cache_resource
def get_model():
    """Load the calibrated model once per server process."""
    return load_calibrated()


@st.cache_data
def get_reference() -> pd.DataFrame:
    return helpers.training_reference()


@st.cache_data(show_spinner="Scoring customers...", max_entries=2)
def score_upload(data: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and score an uploaded CSV once; reruns (filter clicks) reuse the result.

    Streamlit reruns the whole script on every widget change, so without this cache each click
    on the tier filter re-scored the entire file (about 60 s at 70,000 rows). A file that fails
    validation raises ``ValueError`` and is not cached.
    """
    batch = helpers.prepare_batch(helpers.read_csv_upload(data))
    return batch, helpers.score(model, batch)


@st.cache_data(show_spinner="Scoring customers...", max_entries=1)
def score_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same as :func:`score_upload` for the built-in sample batch."""
    batch = helpers.prepare_batch(helpers.sample_batch())
    return batch, helpers.score(model, batch)


def tier_badge(tier: str) -> str:
    color = TIER_COLORS.get(tier, "#888")
    return (
        f"<span style='background:{color};color:white;padding:4px 12px;"
        f"border-radius:12px;font-weight:600'>{tier} risk</span>"
    )


# --- Guard: pipeline must have run ---------------------------------------------
if not helpers.model_available():
    st.title("Churn Risk Dashboard")
    st.error(
        "No trained model found in `models/`. Run these from the project root, then reload:\n\n"
        "```\npython -m src.data.download\n"
        "python -m src.pipeline\n```"
    )
    st.stop()

model = get_model()

# --- Sidebar ---------------------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.write(
        f"A **{model.name}** machine-learning model trained on the IBM Telco churn data. "
        "Each score is the chance (0-100%) that a customer leaves within a month."
    )
    st.markdown(
        f"- **High**: chance of leaving ≥ {model.threshold:.0%}, so contact them\n"
        f"- **Medium**: ≥ {model.medium_cutoff:.0%}, above-average risk\n"
        f"- **Low**: everything else"
    )
    st.caption(
        "Costs and savings used for profit estimates are placeholders: replace them in "
        "`src/config.py`. Reasons come from SHAP, a method that shows which facts pushed the "
        "score up or down."
    )
    st.caption(helpers.provenance_caption(helpers.load_model_card()))

st.title("📉 Churn Risk Dashboard")
st.caption(
    "Estimate how likely a telecom customer is to leave in the next month, why, and what to do "
    "about it. Score one customer, or upload a CSV to rank many."
)
for notice in helpers.model_notices():
    (st.warning if notice.level == "warning" else st.info)(notice.message)
tab_single, tab_batch, tab_insights = st.tabs(
    ["Single customer", "Batch scoring", "Model insights"]
)

# --- Tab 1: single customer ------------------------------------------------------
with tab_single:
    opts = helpers.FORM_OPTIONS
    helpers.init_form_state(st.session_state)

    # Example buttons fill the form and score straight away (see helpers.apply_example).
    hint, *example_cols = st.columns([2.2, 1.3, 1.3, 1.3], vertical_alignment="center")
    hint.markdown("Start from an example, or fill in the details and press **Score customer**.")
    for col, name in zip(example_cols, helpers.EXAMPLE_CUSTOMERS, strict=True):
        col.button(
            name,
            key=f"example_{name}",
            on_click=helpers.apply_example,
            args=(st.session_state, name),
            width="stretch",
        )

    # The result sits between the examples and the form, so it appears right under the button
    # that was pressed (on a phone the form alone is several screens tall).
    result_box = st.container()

    def pick(label: str, col: str, container, **kwargs) -> object:
        return container.selectbox(label, opts[col], key=col, **kwargs)

    with st.form("customer"):
        # A second Score button at the top, so it is on screen even on a short laptop display.
        top_submit = st.form_submit_button("Score customer", key="score_top", type="primary")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown("**Account**")
        inputs = {
            "tenure": c1.number_input(
                "Tenure (months)",
                0,
                100,
                key="tenure",
                help="Whole months, 0 to 100. 0 means signed up but not yet billed; only 11 such "
                "customers are in the training data and none churned.",
            ),
            "MonthlyCharges": c1.number_input(
                "Monthly charges",
                0.0,
                200.0,
                step=5.0,
                key="MonthlyCharges",
                help="0 to 200. The training data runs from about 18 to 119.",
            ),
            "Contract": pick("Contract", "Contract", c1),
            "PaymentMethod": pick("Payment method", "PaymentMethod", c1),
            "PaperlessBilling": pick("Paperless billing", "PaperlessBilling", c1),
        }
        c2.markdown("**Internet services**")
        for label, col in [
            ("Internet service", "InternetService"),
            ("Online security", "OnlineSecurity"),
            ("Tech support", "TechSupport"),
            ("Online backup", "OnlineBackup"),
        ]:
            inputs[col] = pick(label, col, c2)
        c3.markdown("**Phone and extras**")
        for label, col in [
            ("Phone service", "PhoneService"),
            ("Multiple lines", "MultipleLines"),
            ("Device protection", "DeviceProtection"),
            ("Streaming TV", "StreamingTV"),
            ("Streaming movies", "StreamingMovies"),
        ]:
            inputs[col] = pick(label, col, c3)
        c4.markdown("**Customer**")
        for label, col in [
            ("Gender", "gender"),
            ("Senior citizen", "SeniorCitizen"),
            ("Partner", "Partner"),
            ("Dependents", "Dependents"),
        ]:
            kwargs = (
                {"format_func": lambda v: "Yes" if v else "No"} if col == "SeniorCitizen" else {}
            )
            inputs[col] = pick(label, col, c4, **kwargs)
        bottom_submit = st.form_submit_button("Score customer", type="primary")
    submitted = st.session_state.pop(helpers.SCORE_NOW_KEY, False) or top_submit or bottom_submit

    if submitted:
        normalised = helpers.normalise_form_inputs(inputs)
        try:
            conflict = helpers.form_conflict_message(normalised)
            if conflict:
                raise ValueError(conflict)
            customer = clean(helpers.make_customer(normalised))
        except ValueError as err:
            st.session_state.pop("single_result", None)
            with result_box:
                st.error(str(err))
        else:
            # Streamlit reruns this whole script on every click anywhere (for example in the
            # batch tab), so the finished result is kept in the session instead of being
            # recomputed, or lost, on each rerun.
            with result_box, st.spinner("Scoring..."):
                result = helpers.score(model, customer).iloc[0]
                alt = None
                if inputs["Contract"] == "Month-to-month":
                    alt = helpers.what_if(model, customer, {"Contract": "One year"})
                fig = helpers.customer_waterfall(model, customer)
            plt.close(fig)  # the figure object stays usable; this only frees pyplot's registry
            st.session_state["single_result"] = {
                "result": result,
                "alt": alt,
                "fig": fig,
                "cautions": helpers.caution_notes(inputs),
                "contract": inputs["Contract"],
            }
    shown = st.session_state.get("single_result")
    if shown is not None:
        result, alt = shown["result"], shown["alt"]
        with result_box:
            st.info(
                helpers.risk_summary(
                    result["churn_probability"],
                    result["risk_tier"],
                    model.threshold,
                    model.medium_cutoff,
                )
            )
            for note in shown.get("cautions", []):
                st.warning(note)
            left, right = st.columns([1, 2])
            with left:
                st.metric("Churn probability", f"{result['churn_probability']:.0%}")
                st.markdown(tier_badge(result["risk_tier"]), unsafe_allow_html=True)
                if result["risk_tier"] == "Low":
                    st.markdown("#### Minor factors")
                    st.caption("Nothing here raises the risk much.")
                else:
                    st.markdown("#### Top reasons")
                reasons = [
                    helpers.pretty_reason(result[f"reason_{k}"])
                    for k in (1, 2, 3)
                    if result[f"reason_{k}"]
                ]
                if reasons:
                    st.markdown("\n".join(f"- {r}" for r in reasons))
                elif result["risk_tier"] != "Low":
                    st.markdown("_No risk-increasing factors_")
                st.markdown("#### Recommended action")
                st.markdown(f"**{result['primary_action']}**")
                if result["secondary_action"]:
                    st.markdown(f"Also: {result['secondary_action']}")
                if alt is not None:
                    st.markdown("#### What if")
                    st.metric(
                        "On a 1-year contract",
                        f"{alt:.0%}",
                        delta=f"{100 * (alt - result['churn_probability']):+.0f} pts",
                        delta_color="inverse",
                    )
                    st.caption(
                        "Model estimate, not a causal effect: test offers with a control group."
                    )
                elif shown.get("contract") != "Month-to-month":
                    st.caption("The what-if estimate is only shown for month-to-month customers.")
            with right:
                st.markdown("#### What drives this score")
                st.caption(
                    "Red bars push the risk up, blue bars pull it down (the numbers are the "
                    "model's own internal scale, so compare bar sizes rather than reading values)."
                )
                st.pyplot(shown["fig"], clear_figure=False)
            st.divider()
        st.caption(
            f"Latest result: {result['churn_probability']:.0%} ({result['risk_tier']} risk). "
            "The full result is shown above, under the example buttons."
        )

# --- Tab 2: batch scoring ------------------------------------------------------------
with tab_batch:
    st.subheader("Score a batch of customers")
    st.markdown(
        "1. Prepare a CSV with `customerID` plus the 19 customer columns (a `Churn` column is "
        "allowed and ignored).\n"
        "2. Upload it below, or press **Use sample** to see how it works.\n"
        "3. Filter the ranked list, then download it."
    )
    st.download_button(
        "Download a CSV template",
        helpers.batch_template_csv(),
        file_name="churn_upload_template.csv",
        mime="text/csv",
        help="One example row in exactly the format the upload expects.",
    )
    up_col, sample_col = st.columns([3, 1])
    # Changing the uploader's key is how Streamlit empties it, so the sample button can replace
    # a file that is already loaded (an upload used to win silently over the button).
    uploader_key = f"batch_upload_{st.session_state.get('uploader_generation', 0)}"
    upload = up_col.file_uploader("Customer CSV", type="csv", key=uploader_key)
    if sample_col.button("Use sample (200 test customers)"):
        st.session_state["batch_sample"] = True
        st.session_state["uploader_generation"] = st.session_state.get("uploader_generation", 0) + 1
        st.rerun()
    if upload is not None:
        st.session_state["batch_sample"] = False  # a newly chosen file replaces the sample

    batch = risk = None
    try:
        if upload is not None:
            batch, risk = score_upload(upload.getvalue())
        elif st.session_state.get("batch_sample"):
            batch, risk = score_sample()
    except ValueError as err:
        st.error(f"Could not read the file: {err}")
        st.caption("Not sure about the format? Download the CSV template above.")
    if batch is not None and risk is not None:
        counts = risk["risk_tier"].value_counts()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Customers", f"{len(risk):,}")
        m2.metric("High risk (contact)", f"{counts.get('High', 0):,}")
        m3.metric("Medium", f"{counts.get('Medium', 0):,}")
        m4.metric("Expected churners", f"{risk['churn_probability'].sum():,.0f}")

        tiers = st.multiselect(
            "Show tiers",
            ["High", "Medium", "Low"],
            default=["High"],
            help="High = contact; Medium = above-average risk; Low = everything else.",
        )
        view = risk[risk["risk_tier"].isin(tiers)]
        if not tiers:
            st.caption("Choose at least one tier to see customers.")
        else:
            st.caption(f"Showing {len(view):,} of {len(risk):,} customers, highest risk first.")
        columns = {}
        for col, label in helpers.BATCH_COLUMN_LABELS.items():
            width = helpers.BATCH_WIDE_COLUMNS.get(col)
            columns[col] = st.column_config.Column(label, width=width)
        columns["churn_probability"] = st.column_config.ProgressColumn(
            "Churn probability", min_value=0.0, max_value=1.0, format="%.2f"
        )
        st.dataframe(
            helpers.batch_view(view),
            hide_index=True,
            width="stretch",
            column_config=columns,
            column_order=helpers.BATCH_DISPLAY_ORDER,
        )
        dl_contact, dl_all = st.columns(2)
        dl_contact.download_button(
            "Download contact list (High risk only)",
            helpers.to_csv_bytes(helpers.contact_list(risk)),
            file_name="contact_list.csv",
            mime="text/csv",
        )
        dl_all.download_button(
            "Download full ranked list (CSV)",
            helpers.to_csv_bytes(risk),
            file_name="customer_risk_list.csv",
            mime="text/csv",
        )

        st.markdown("#### Does this file look like the training data?")
        st.caption(
            "Compares each column with the customers the model learned from. **stable** means "
            "no concern, **investigate** means a noticeable difference, and **major** means "
            f"scores may be unreliable. (PSI is the measure used: under {PSI_MODERATE} stable, "
            f"{PSI_MODERATE} to {PSI_MAJOR} investigate, {PSI_MAJOR} or more major. See "
            "reports/monitoring_plan.md.)"
        )
        if not helpers.drift_check_reliable(len(batch)):
            st.info(
                f"Not checked for fewer than {MIN_DRIFT_ROWS} customers: a small file looks "
                f"different from the training data by chance (this file has {len(batch)})."
            )
        else:
            drift = drift_report(get_reference(), batch)
            st.dataframe(
                drift,
                hide_index=True,
                column_config={
                    "feature": st.column_config.Column("Column"),
                    "psi": st.column_config.NumberColumn("Shift (PSI)", format="%.3f"),
                    "status": st.column_config.Column("Verdict"),
                },
            )
            if (drift["status"] == "major").any():
                st.warning("Major drift detected: scores for this batch may be unreliable.")

# --- Tab 3: insights -------------------------------------------------------------------
with tab_insights:
    insights = helpers.load_insights()
    st.info(helpers.SNAPSHOT_CAVEAT)
    cards = helpers.headline_metrics(insights)
    if cards:
        for col, (label, value) in zip(st.columns(len(cards)), cards.items(), strict=True):
            col.metric(label, value, help=helpers.METRIC_HELP.get(label))

    # Display names only; the saved CSVs keep their column names.
    num, text = st.column_config.NumberColumn, st.column_config.Column
    tier_columns = {
        "risk_tier": text("Risk tier"),
        "customers": num("Customers", format="localized"),
        "mean_probability": num("Predicted churn", format="%.1f%%"),
        "actual_churn_rate": num("Actual churn", format="%.1f%%"),
        "share_of_churners": num("Of all churners", format="%.1f%%"),
    }
    strategy_columns = {
        "strategy": text("Strategy"),
        "contacts": num("Contacted", format="localized"),
        "customers_saved": num("Saved", format="localized"),
        "profit": num("Profit", format="localized"),
    }
    left, right = st.columns(2)
    if insights.tiers is not None:
        left.markdown("#### Risk tiers (test set)")
        tiers_table = helpers.tiers_view(insights.tiers)
        left.dataframe(
            tiers_table,
            hide_index=True,
            column_config={c: v for c, v in tier_columns.items() if c in tiers_table},
        )
    if insights.strategies is not None:
        right.markdown("#### Targeting strategies (test set)")
        right.dataframe(
            insights.strategies[list(strategy_columns)],
            hide_index=True,
            column_config=strategy_columns,
        )

    figs = list(insights.figures.items())
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, (title, path) in zip(cols, figs[i : i + 2], strict=False):
            col.markdown(f"#### {title}")
            col.image(str(path), width="stretch", caption=helpers.INSIGHT_FIGURE_NOTES.get(title))

    st.caption("Full write-up: reports/final_report.md")
