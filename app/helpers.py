"""Testable logic behind the Streamlit app (no Streamlit imports here).

``app.py`` only lays out widgets; everything that transforms data lives in this module
so it can be unit-tested.
"""

from __future__ import annotations

import io
import json
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.config import (
    FIGURES_DIR,
    ID_COL,
    MAX_MONTHLY_CHARGES,
    MAX_TENURE_MONTHS,
    MAX_TOTAL_CHARGES,
    METRICS_DIR,
    MODEL_MAX_AGE_DAYS,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DATA_FILE,
    TARGET_COL,
    TOTAL_CHARGES_RATIO_RANGE,
)
from src.data.clean import clean
from src.data.load import EXPECTED_COLUMNS
from src.explain.shap_analysis import (
    FEATURE_LABELS,
    HIDDEN_FROM_REASONS,
    compute_shap,
    group_shap,
    plot_customer_waterfall,
    pretty_reason,
)
from src.features.pipeline import RAW_CATEGORICAL
from src.models.model_card import file_sha256, library_versions
from src.models.monitor import MIN_DRIFT_ROWS
from src.models.predict import CALIBRATED_MODEL_FILE, CalibratedModel, build_risk_list

FEATURE_COLUMNS: list[str] = [c for c in EXPECTED_COLUMNS if c not in (ID_COL, TARGET_COL)]

YES_NO: list[str] = ["Yes", "No"]
INTERNET_ADDON: list[str] = ["No", "Yes", "No internet service"]

# Choices for the single-customer form, in the raw Telco format.
FORM_OPTIONS: dict[str, list[Any]] = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["Fiber optic", "DSL", "No"],
    "OnlineSecurity": INTERNET_ADDON,
    "OnlineBackup": INTERNET_ADDON,
    "DeviceProtection": INTERNET_ADDON,
    "TechSupport": INTERNET_ADDON,
    "StreamingTV": INTERNET_ADDON,
    "StreamingMovies": INTERNET_ADDON,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

# Defaults: a typical high-risk profile, so the demo shows something interesting.
DEFAULT_CUSTOMER: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
}


# Starting points for the form. Each passes the same consistency checks as a real customer, and
# lands in a different risk tier on the shipped model (a test checks this when it is present).
EXAMPLE_CUSTOMERS: dict[str, dict[str, Any]] = {
    "High-risk example": dict(DEFAULT_CUSTOMER),
    "Medium-risk example": {
        **DEFAULT_CUSTOMER,
        "tenure": 9,
        "Partner": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "StreamingTV": "No",
        "MonthlyCharges": 55.0,
    },
    "Low-risk example": {
        **DEFAULT_CUSTOMER,
        "tenure": 60,
        "Partner": "Yes",
        "Dependents": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 65.0,
    },
}
SCORE_NOW_KEY: str = "_score_now"


def init_form_state(state: MutableMapping[str, Any]) -> None:
    """Give every form field its starting value, without overwriting what the user chose."""
    for col, value in DEFAULT_CUSTOMER.items():
        state.setdefault(col, value)


def apply_example(state: MutableMapping[str, Any], name: str) -> None:
    """Fill the form with one of :data:`EXAMPLE_CUSTOMERS` and ask for it to be scored at once.

    Args:
        state: Streamlit's ``session_state`` (any mutable mapping works, which keeps this
            testable). The form's widgets use the column names as their keys.
        name: Key of :data:`EXAMPLE_CUSTOMERS`.

    Raises:
        KeyError: If ``name`` is not an example.
    """
    state.update(EXAMPLE_CUSTOMERS[name])
    state[SCORE_NOW_KEY] = True


def risk_summary(probability: float, tier: str, threshold: float, medium_cutoff: float) -> str:
    """One plain-language sentence saying what a score means and what to do about it."""
    per_100 = round(probability * 100)
    head = f"About {per_100} in 100 customers like this are expected to leave in the next month."
    if tier == "High":
        return (
            f"{head} That is above the {threshold:.0%} contact line, so retention outreach is "
            "recommended."
        )
    if tier == "Medium":
        return (
            f"{head} That is above the average churn rate ({medium_cutoff:.0%}) but below the "
            f"{threshold:.0%} contact line, so a low-cost nudge is enough."
        )
    return (
        f"{head} That is below the average churn rate ({medium_cutoff:.0%}), so no action is "
        "needed."
    )


def model_available(path: Path = CALIBRATED_MODEL_FILE) -> bool:
    """Whether the pipeline has produced the calibrated model."""
    return path.exists()


MODEL_CARD_FILE: Path = MODELS_DIR / "model_card.json"
FINAL_MODEL_FILE: Path = MODELS_DIR / "final_model.joblib"
MTIME_TOLERANCE_SECONDS: float = 5.0


@dataclass(frozen=True)
class Notice:
    """A message about the loaded model for the dashboard to show.

    ``level`` is ``"warning"`` when the model may not match its data or environment, and
    ``"info"`` for context that does not need action.
    """

    level: str
    message: str


def load_model_card(path: Path = MODEL_CARD_FILE) -> dict[str, Any] | None:
    """The model card written by the pipeline, or ``None`` if absent or unreadable."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=4)
def _sha256_cached(path: str, mtime_ns: int, size: int) -> str:
    """Hash a file, remembering the result until the file changes."""
    return file_sha256(Path(path))


def _current_data_hash(raw_file: Path) -> str | None:
    try:
        stat = raw_file.stat()
    except OSError:
        return None
    return _sha256_cached(str(raw_file), stat.st_mtime_ns, stat.st_size)


def model_notices(
    card_path: Path = MODEL_CARD_FILE,
    raw_file: Path = RAW_DATA_FILE,
    model_file: Path = FINAL_MODEL_FILE,
    now: datetime | None = None,
    max_age_days: int = MODEL_MAX_AGE_DAYS,
) -> list[Notice]:
    """Check that the model on disk still matches the data and environment it was trained in.

    Compares the model card written by the pipeline with the current state: the raw data hash,
    the model file's modification time, the installed library versions, and the model's age.
    A missing raw data file is not an error (a deployed app may not ship the data), so that
    check is skipped.

    Args:
        card_path: Model card JSON.
        raw_file: Current raw data file.
        model_file: Trained model artifact the card describes.
        now: Current time (for tests); defaults to the real time.
        max_age_days: Age after which an info note is shown.

    Returns:
        Warnings first, then info notes; empty when everything matches.
    """
    card = load_model_card(card_path)
    if card is None:
        return [
            Notice(
                "info",
                "No model card found, so this model cannot be checked against its data. "
                "Run `python -m src.pipeline` (or `python -m src.models.model_card`) to create it.",
            )
        ]
    if not (
        isinstance(card.get("data"), dict)
        and "sha256" in card["data"]
        and isinstance(card.get("code"), dict)
        and isinstance(card["code"].get("libraries"), dict)
    ):
        return [
            Notice(
                "info",
                "The model card is incomplete or from an older version, so the model cannot be "
                "checked. Run `python -m src.models.model_card` to rewrite it.",
            )
        ]
    notices: list[Notice] = []

    data_hash = _current_data_hash(raw_file)
    if data_hash is not None and data_hash != card["data"]["sha256"]:
        notices.append(
            Notice(
                "warning",
                "The raw data has changed since this model was trained. "
                "Rerun `python -m src.pipeline` to retrain on the current data.",
            )
        )

    trained_at = card.get("model_trained_at")
    if trained_at and model_file.exists():
        recorded = datetime.fromisoformat(trained_at)
        actual = datetime.fromtimestamp(model_file.stat().st_mtime, UTC)
        if abs((actual - recorded).total_seconds()) > MTIME_TOLERANCE_SECONDS:
            notices.append(
                Notice(
                    "warning",
                    "The model file was replaced after its model card was written, so the card "
                    "may not describe it. Rerun `python -m src.models.model_card`.",
                )
            )

    installed = library_versions(tuple(card["code"]["libraries"]))
    changed = [
        f"{name} {was} → {installed[name]}"
        for name, was in card["code"]["libraries"].items()
        if was is not None and installed[name] != was
    ]
    if changed:
        notices.append(
            Notice(
                "warning",
                "Library versions differ from training, which can change a saved model's "
                f"behaviour: {', '.join(changed)}.",
            )
        )

    if trained_at:
        now = now if now is not None else datetime.now(UTC)
        age_days = (now - datetime.fromisoformat(trained_at)).days
        if age_days > max_age_days:
            notices.append(
                Notice(
                    "info",
                    f"This model was trained {age_days} days ago. Check the monitoring plan's "
                    "retraining triggers.",
                )
            )
    return sorted(notices, key=lambda n: n.level != "warning")


def provenance_caption(card: dict[str, Any] | None) -> str:
    """One line for the sidebar saying when and on what the model was trained."""
    if card is None:
        return "Provenance unknown (no model card)."
    trained_at = card.get("model_trained_at")
    trained = trained_at[:10] if trained_at else "unknown date"
    commit = (card.get("code") or {}).get("commit")
    sha = (card.get("data") or {}).get("sha256")
    parts = [f"Trained {trained}"]
    if sha:
        parts.append(f"data {sha[:8]}")
    if commit:
        parts.append(f"commit {commit[:7]}")
    return " · ".join(parts)


INTERNET_ADDON_COLS: list[str] = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def consistency_problems(
    cats: dict[str, pd.Series],
    tenure: pd.Series,
    monthly: pd.Series,
    total: pd.Series,
) -> list[tuple[str, pd.Series]]:
    """Combinations of fields that cannot both be true, as ``(message, row mask)`` pairs.

    Each column is checked on its own elsewhere; this catches rows whose columns contradict each
    other (internet add-ons without internet service, multiple lines without a phone, a total
    that does not match tenure and monthly charges, part-months of tenure). The model scores
    such rows without complaint, so they are rejected up front. The real Telco data has none.

    Args:
        cats: Stripped text for ``InternetService``, ``PhoneService``, ``MultipleLines`` and the
            internet add-on columns, as strings (missing values as ``""``).
        tenure: Numeric tenure in months (NaN where unparseable).
        monthly: Numeric monthly charges.
        total: Numeric total charges, with a blank already read as 0 for tenure-0 rows.

    Returns:
        One pair per rule that at least one row breaks; empty when everything is consistent.
    """
    found: list[tuple[str, pd.Series]] = []

    def add(message: str, mask: pd.Series) -> None:
        mask = mask.fillna(False).astype(bool)
        if mask.any():
            found.append((message, mask))

    no_internet = cats["InternetService"] == "No"
    none_text = "No internet service"
    has_addon_but_no_internet = no_internet & pd.concat(
        [cats[c] != none_text for c in INTERNET_ADDON_COLS], axis=1
    ).any(axis=1)
    add(
        "'InternetService' is 'No' but an internet add-on (OnlineSecurity, OnlineBackup, "
        "DeviceProtection, TechSupport, StreamingTV, StreamingMovies) is not 'No internet service'",
        has_addon_but_no_internet,
    )
    internet_but_marked_none = ~no_internet & pd.concat(
        [cats[c] == none_text for c in INTERNET_ADDON_COLS], axis=1
    ).any(axis=1)
    add(
        "'InternetService' is not 'No' but an internet add-on says 'No internet service'",
        internet_but_marked_none & (cats["InternetService"] != ""),
    )
    no_phone = cats["PhoneService"] == "No"
    add(
        "'PhoneService' is 'No' but 'MultipleLines' is not 'No phone service'",
        no_phone & (cats["MultipleLines"] != "No phone service"),
    )
    add(
        "'PhoneService' is 'Yes' but 'MultipleLines' is 'No phone service'",
        (cats["PhoneService"] == "Yes") & (cats["MultipleLines"] == "No phone service"),
    )
    add("'tenure' must be a whole number of months", tenure.notna() & (tenure % 1 != 0))
    add("'tenure' is 0 but 'TotalCharges' is above 0", (tenure == 0) & (total > 0))
    add(
        "'tenure' is above 0 and 'MonthlyCharges' is above 0 but 'TotalCharges' is 0",
        (tenure > 0) & (monthly > 0) & (total == 0),
    )
    expected = tenure * monthly
    ratio = total / expected.where(expected > 0)
    low, high = TOTAL_CHARGES_RATIO_RANGE
    add(
        f"'TotalCharges' is not close to tenure x MonthlyCharges (expected {low:g} to {high:g} "
        "times that amount)",
        (ratio < low) | (ratio > high),
    )
    return found


def _cats_from(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Stripped, string-typed copies of the columns :func:`consistency_problems` compares."""
    cols = ["InternetService", "PhoneService", "MultipleLines", *INTERNET_ADDON_COLS]
    return {c: frame[c].astype("string").str.strip().fillna("") for c in cols}


def normalise_form_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Fill in the "not applicable" values the data uses when a service is absent.

    A customer with no internet has "No internet service" for every add-on, and one with no
    phone has "No phone service" for MultipleLines, never plain "No". The form's add-ons default
    to "No", so picking "No" for internet or phone alone is unambiguous and is completed here.
    A real contradiction (an add-on of "Yes" without internet) is left for
    :func:`make_customer` to reject.

    Args:
        inputs: Form values; not modified.

    Returns:
        A copy with plain "No" replaced where the parent service is "No".
    """
    out = dict(inputs)
    if out.get("InternetService") == "No":
        for col in INTERNET_ADDON_COLS:
            if out.get(col) == "No":
                out[col] = "No internet service"
    if out.get("PhoneService") == "No" and out.get("MultipleLines") == "No":
        out["MultipleLines"] = "No phone service"
    return out


def _join(names: list[str]) -> str:
    """``["A", "B", "C"]`` -> ``"A, B and C"``."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def form_conflict_message(inputs: dict[str, Any]) -> str | None:
    """A plain sentence naming the form fields that contradict each other, or ``None``.

    Meant to run on :func:`normalise_form_inputs` output, where a plain "No" add-on has already
    been completed. What is left is a real contradiction: for example Streaming TV "Yes" with
    no internet. :func:`make_customer` would reject the same rows with a more technical message.
    """
    internet = inputs.get("InternetService")
    addons = [(FEATURE_LABELS[c], inputs.get(c)) for c in INTERNET_ADDON_COLS]
    if internet == "No":
        yes = [name for name, value in addons if value == "Yes"]
        if yes:
            plural = len(yes) > 1
            return (
                f"Internet service is set to 'No', but {_join(yes)} {'are' if plural else 'is'} "
                f"'Yes'. Set {'them' if plural else 'it'} to 'No', or choose an internet service."
            )
    elif internet is not None:
        none = [name for name, value in addons if value == "No internet service"]
        if none:
            plural = len(none) > 1
            return (
                f"Internet service is '{internet}', but {_join(none)} "
                f"{'are' if plural else 'is'} 'No internet service'. Choose 'Yes' or 'No' for "
                f"{'them' if plural else 'it'}, or set Internet service to 'No'."
            )
    phone, lines = inputs.get("PhoneService"), inputs.get("MultipleLines")
    if phone == "No" and lines == "Yes":
        return (
            "Phone service is set to 'No', but Multiple lines is 'Yes'. Set Multiple lines to "
            "'No', or set Phone service to 'Yes'."
        )
    if phone == "Yes" and lines == "No phone service":
        return (
            "Phone service is 'Yes', but Multiple lines is 'No phone service'. Choose 'Yes' or "
            "'No' for Multiple lines, or set Phone service to 'No'."
        )
    return None


def caution_notes(inputs: dict[str, Any]) -> list[str]:
    """Warnings to show next to a score when the inputs are where the model knows least."""
    notes: list[str] = []
    if float(inputs.get("tenure", 1)) == 0:
        notes.append(
            "Tenure 0 means the customer has not been billed yet. The model saw only 11 such "
            "customers (none churned), so treat this score with extra caution."
        )
    return notes


def make_customer(inputs: dict[str, Any], customer_id: str = "NEW-CUSTOMER") -> pd.DataFrame:
    """Build a one-row raw customer frame from form inputs.

    ``TotalCharges`` defaults to ``tenure * MonthlyCharges`` when not given, which matches
    the data (ratio median 1.00 in EDA).

    Raises:
        ValueError: If a required field is missing, a numeric value is negative, or fields
            contradict each other (see :func:`consistency_problems`).
    """
    row = dict(inputs)
    row.setdefault(
        "TotalCharges", float(row.get("tenure", 0)) * float(row.get("MonthlyCharges", 0))
    )
    missing = [c for c in FEATURE_COLUMNS if c not in row]
    if missing:
        raise ValueError(f"Missing fields: {missing}")
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        value = float(row[col])
        if not np.isfinite(value):
            raise ValueError(f"{col} must be a finite number")
        if value < 0:
            raise ValueError(f"{col} cannot be negative")
    frame = pd.DataFrame([{ID_COL: customer_id, **{c: row[c] for c in FEATURE_COLUMNS}}])
    for message, _ in consistency_problems(
        _cats_from(frame),
        pd.to_numeric(frame["tenure"]),
        pd.to_numeric(frame["MonthlyCharges"]),
        pd.to_numeric(frame["TotalCharges"]),
    ):
        raise ValueError(message)
    return frame


NUMERIC_LIMITS: dict[str, float] = {
    "tenure": MAX_TENURE_MONTHS,
    "MonthlyCharges": MAX_MONTHLY_CHARGES,
    "TotalCharges": MAX_TOTAL_CHARGES,
}
SENIOR_TEXT: dict[str, int] = {"0": 0, "1": 1, "0.0": 0, "1.0": 1, "no": 0, "yes": 1}
MAX_EXAMPLES: int = 3


def _examples(values: pd.Series) -> str:
    """Up to :data:`MAX_EXAMPLES` distinct values, quoted, plus how many more there are."""
    distinct = list(dict.fromkeys(values.astype(str)))
    shown = ", ".join(f"'{v}'" for v in distinct[:MAX_EXAMPLES])
    more = len(distinct) - MAX_EXAMPLES
    return shown + (f" and {more} more" if more > 0 else "")


def _where(raw: pd.DataFrame, mask: pd.Series) -> str:
    """Count of offending rows and the first few customer IDs."""
    ids = raw.loc[mask, ID_COL].head(MAX_EXAMPLES)
    return f"{int(mask.sum())} row(s), e.g. customerID {', '.join(ids)}"


def _batch_problems(raw: pd.DataFrame) -> list[str]:
    """Everything wrong with the values in an uploaded batch (empty list if none)."""
    problems: list[str] = []

    num: dict[str, pd.Series] = {}
    for col, cap in NUMERIC_LIMITS.items():
        text = raw[col].astype("string").str.strip()
        blank = text.isna() | (text == "")
        num[col] = pd.to_numeric(text.where(~blank), errors="coerce")
        # A blank TotalCharges is valid only for brand-new customers (tenure 0).
        allowed_blank = blank & (num["tenure"] == 0) if col == "TotalCharges" else blank & False
        missing = blank & ~allowed_blank
        not_number = ~blank & num[col].isna()
        if missing.any():
            problems.append(f"'{col}' is blank or missing in {_where(raw, missing)}")
        if not_number.any():
            problems.append(
                f"'{col}' has non-numeric values ({_examples(raw.loc[not_number, col])}) "
                f"in {_where(raw, not_number)}; remove units or text"
            )
        negative = num[col] < 0
        if negative.any():
            problems.append(f"'{col}' is negative in {_where(raw, negative)}")
        too_big = num[col] > cap
        if too_big.any():
            problems.append(
                f"'{col}' is above {cap:g}, which looks like a data error, in "
                f"{_where(raw, too_big)}"
            )

    senior = raw["SeniorCitizen"].astype("string").str.strip().str.lower().map(SENIOR_TEXT)
    if senior.isna().any():
        bad = senior.isna()
        found = _examples(raw.loc[bad, "SeniorCitizen"])
        problems.append(
            f"'SeniorCitizen' must be 0/1 (or No/Yes); found {found} in {_where(raw, bad)}"
        )

    for col in RAW_CATEGORICAL:
        allowed = [str(v) for v in FORM_OPTIONS[col]]
        text = raw[col].astype("string").str.strip()
        blank = text.isna() | (text == "")
        unknown = ~blank & ~text.isin(allowed)
        if blank.any():
            problems.append(f"'{col}' is blank or missing in {_where(raw, blank)}")
        if unknown.any():
            hints = {
                v: next((a for a in allowed if a.lower() == v.lower()), None)
                for v in dict.fromkeys(text[unknown].astype(str))
            }
            fixes = [f"'{v}' -> '{a}'" for v, a in hints.items() if a][:MAX_EXAMPLES]
            hint = f" Did you mean: {', '.join(fixes)}?" if fixes else ""
            problems.append(
                f"'{col}' has unrecognised values ({_examples(text[unknown])}) in "
                f"{_where(raw, unknown)}. Allowed: {', '.join(allowed)}.{hint}"
            )

    total = num["TotalCharges"].fillna(0)  # a blank is only allowed (above) for tenure 0
    for message, mask in consistency_problems(
        _cats_from(raw), num["tenure"], num["MonthlyCharges"], total
    ):
        problems.append(f"{message}, in {_where(raw, mask)}")
    return problems


def prepare_batch(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean an uploaded batch in the raw Telco format.

    A ``Churn`` column is allowed (e.g. labelled history) and is dropped, so the
    ranked list never shows the outcome. Every value is checked before scoring, because the
    model silently treats an unrecognised category (for example a wrong-case ``CONTRACT``
    value) as "none of the above" and gives a confident but wrong score. All problems are
    reported together so the file can be fixed in one pass.

    Raises:
        ValueError: On an empty file, missing columns, duplicate customer IDs, or invalid
            values (blank/non-numeric/negative/implausible numbers, ``SeniorCitizen`` not
            0/1, categories outside the training categories, or fields that contradict each
            other such as internet add-ons without internet service).
    """
    if raw.empty:
        raise ValueError("The file has no rows")
    missing = [c for c in [ID_COL, *FEATURE_COLUMNS] if c not in raw.columns]
    if missing:
        shown = ", ".join(missing[:5]) + (
            f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        )
        raise ValueError(
            f"Missing columns: {shown}. Check that the header row matches the template "
            "(spelling and capital letters matter)."
        )
    raw = raw.copy()
    blank_id = raw[ID_COL].isna() | raw[ID_COL].astype("string").str.strip().eq("")
    if blank_id.any():
        raise ValueError(f"{int(blank_id.sum())} row(s) have a blank {ID_COL}")
    raw[ID_COL] = raw[ID_COL].astype(str).str.strip()  # " A1 " and "A1" are the same customer
    duplicated = raw[ID_COL].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            f"Duplicate {ID_COL} values in the file (spaces around an ID are ignored): "
            f"{_examples(raw.loc[duplicated, ID_COL])}"
        )
    raw = raw[[ID_COL, *FEATURE_COLUMNS]]
    problems = _batch_problems(raw)
    if problems:
        raise ValueError(
            f"Found {len(problems)} problem(s) in the file:\n- " + "\n- ".join(problems)
        )
    raw = raw.assign(
        SeniorCitizen=raw["SeniorCitizen"].astype("string").str.strip().str.lower().map(SENIOR_TEXT)
    )
    return clean(raw)


def read_csv_upload(data: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes, keeping IDs and TotalCharges as text like the raw file.

    Raises:
        ValueError: With a plain-language message if the file is empty, is not UTF-8 text,
            cannot be parsed, has a first row longer than the header, or looks semicolon- or
            tab-separated.
    """
    if not data.strip():
        raise ValueError("The file is empty")
    try:
        # Only an empty cell is "missing". pandas' default also turns text such as NA, null or
        # None into missing, which made a customer ID of "NA" look blank.
        df = pd.read_csv(
            io.BytesIO(data),
            dtype={ID_COL: str, "TotalCharges": str},
            encoding="utf-8-sig",
            keep_default_na=False,
            na_values=[""],
        )
    except UnicodeDecodeError:
        raise ValueError(
            "The file is not a UTF-8 text CSV. Export it as CSV (not a spreadsheet file)."
        ) from None
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty") from None
    except pd.errors.ParserError as err:
        raise ValueError(f"The file could not be parsed as a CSV: {err}") from err
    if not isinstance(df.index, pd.RangeIndex):
        # pandas quietly shifts every column left when a row has more fields than the header
        raise ValueError(
            "The first row has more values than the header has columns, which shifts every "
            "column. Check for stray commas (put text that contains a comma in quotes)."
        )
    if df.shape[1] == 1 and any(sep in str(df.columns[0]) for sep in (";", "\t", "|")):
        raise ValueError(
            "The file looks semicolon-, tab- or pipe-separated; save it as a comma-separated CSV"
        )
    return df


def drift_check_reliable(n_rows: int) -> bool:
    """Whether a batch is big enough for a PSI drift verdict (see ``MIN_DRIFT_ROWS``)."""
    return n_rows >= MIN_DRIFT_ROWS


def score(model: CalibratedModel, customers: pd.DataFrame) -> pd.DataFrame:
    """Ranked risk list (probability, tier, reasons, actions) for cleaned customers."""
    return build_risk_list(model, customers)


def what_if(model: CalibratedModel, customer: pd.DataFrame, changes: dict[str, Any]) -> float:
    """Calibrated churn probability after changing some attributes of one customer.

    This is the model's answer, not a causal estimate: customers who choose long
    contracts may differ in ways the data doesn't capture.
    """
    unknown = [c for c in changes if c not in customer.columns]
    if unknown:
        raise ValueError(f"Unknown customer attribute(s): {unknown}")
    changed = customer.assign(**changes)
    X = changed.drop(columns=[ID_COL, TARGET_COL], errors="ignore")
    return float(model.predict_proba(X)[0])


def customer_waterfall(model: CalibratedModel, customer: pd.DataFrame) -> Figure:
    """SHAP waterfall (log-odds, grouped by original feature) for one cleaned customer."""
    X = customer.drop(columns=[ID_COL, TARGET_COL], errors="ignore").reset_index(drop=True)
    sv = compute_shap(model.raw, X)
    base_value = float(np.ravel(sv.base_values)[0])
    grouped = group_shap(sv)
    # Hidden columns (gender) get no bar. Their effect is folded into the starting point so the
    # bars still add up exactly to the customer's score.
    hidden = [c for c in HIDDEN_FROM_REASONS if c in grouped.columns]
    base_value += float(grouped[hidden].iloc[0].sum())
    return plot_customer_waterfall(
        grouped.drop(columns=hidden), X, base_value, row=0, max_display=10, pretty_labels=True
    )


FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


def escape_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralize text that a spreadsheet would run as a formula.

    Excel and similar programs treat a cell starting with ``=``, ``+``, ``-``, ``@`` (or a tab
    or carriage return) as a formula. A customer ID such as ``=HYPERLINK(...)`` in an uploaded
    file would then run when the downloaded list is opened. Text cells that start with one of
    those characters get a leading apostrophe, the standard defence (spreadsheets show the
    text as typed and hide the apostrophe). Numeric columns are left alone, so negative numbers
    stay numbers.

    Args:
        df: Frame to export; not modified.

    Returns:
        A copy with the dangerous text cells prefixed.
    """
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]) or pd.api.types.is_bool_dtype(out[col]):
            continue
        out[col] = out[col].map(
            lambda v: f"'{v}" if isinstance(v, str) and v.startswith(FORMULA_PREFIXES) else v
        )
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV bytes for a download button, safe to open in a spreadsheet.

    See :func:`escape_formulas`: values starting with ``=``, ``+``, ``-`` or ``@`` come out
    with a leading apostrophe, so a customer ID that was a formula in the upload stays text.
    """
    return escape_formulas(df).to_csv(index=False).encode("utf-8")


BATCH_COLUMN_LABELS: dict[str, str] = {
    "rank": "Rank",
    "customerID": "Customer",
    "churn_probability": "Churn probability",
    "risk_tier": "Risk",
    "contact": "Contact?",
    "reason_1": "Main reason",
    "reason_2": "2nd reason",
    "reason_3": "3rd reason",
    "primary_action": "Recommended action",
    "secondary_action": "Also",
    "MonthlyCharges": "Monthly charges",
    "InternetService": "Internet",
    "PaymentMethod": "Payment method",
    "tenure": "Tenure (months)",
}


# Columns shown in the batch table, in reading order (the action comes right after the main
# reason so it is not hidden off to the right). The CSV downloads keep every column.
BATCH_DISPLAY_ORDER: list[str] = [
    "rank",
    "customerID",
    "churn_probability",
    "risk_tier",
    "reason_1",
    "primary_action",
    "reason_2",
    "reason_3",
    "secondary_action",
    "tenure",
    "Contract",
    "MonthlyCharges",
    "InternetService",
    "PaymentMethod",
]
BATCH_WIDE_COLUMNS: dict[str, str] = {
    "reason_1": "medium",
    "reason_2": "medium",
    "reason_3": "medium",
    "primary_action": "large",
    "secondary_action": "large",
}


def batch_view(risk: pd.DataFrame) -> pd.DataFrame:
    """The ranked list as shown on screen: reasons reworded for people. Display only."""
    out = risk.copy()
    for col in ("reason_1", "reason_2", "reason_3"):
        out[col] = out[col].map(pretty_reason)
    return out


def batch_template_csv() -> bytes:
    """A one-row CSV in the exact upload format, for users to copy and fill in."""
    example = make_customer(DEFAULT_CUSTOMER, customer_id="EXAMPLE-1")
    return example.to_csv(index=False).encode("utf-8")


def contact_list(risk: pd.DataFrame) -> pd.DataFrame:
    """The customers to contact (High tier), in the ranked order of the full list."""
    return risk[risk["contact"]].reset_index(drop=True)


def sample_batch(path: Path = PROCESSED_DIR / "test.csv", n: int = 200) -> pd.DataFrame:
    """Demo batch: the first ``n`` held-out test customers, outcome column removed."""
    df = pd.read_csv(path, dtype={ID_COL: str}).head(n)
    return df.drop(columns=[TARGET_COL], errors="ignore")


def training_reference(path: Path = PROCESSED_DIR / "train.csv") -> pd.DataFrame:
    """Training split, the reference distribution for drift checks."""
    return pd.read_csv(path, dtype={ID_COL: str})


@dataclass
class Insights:
    """Saved pipeline outputs shown on the Insights tab."""

    model_summary: dict[str, Any] = field(default_factory=dict)
    business_summary: dict[str, Any] = field(default_factory=dict)
    tiers: pd.DataFrame | None = None
    strategies: pd.DataFrame | None = None
    shap_importance: pd.DataFrame | None = None
    figures: dict[str, Path] = field(default_factory=dict)


SNAPSHOT_CAVEAT: str = (
    "Read these numbers as an upper estimate. In this dataset, tenure and total charges for "
    "churned customers are measured when they left, while active customers are measured today, "
    "so the model can partly learn that a short tenure means the customer is already gone. "
    "Details and a sensitivity check: reports/final_report.md, section 6."
)

METRIC_HELP: dict[str, str] = {
    "Test PR-AUC": "How well the model separates customers who leave from those who stay, on "
    "customers it never saw (0 to 1, higher is better).",
    "vs baseline": "Gain over a much simpler model. It is small, so most of the value comes from "
    "who you contact, not from the algorithm.",
    "Top-10% lift": "The riskiest 10% of customers contain this many times more churners than a "
    "random 10%.",
    "Profit / 1,000 customers": "Estimated profit per 1,000 customers if only the High-risk "
    "group is contacted. Costs and savings are placeholders in src/config.py.",
}
INSIGHT_FIGURE_NOTES: dict[str, str] = {
    "Targeting: cumulative gain and lift": "Left: the share of all churners reached as you "
    "contact more customers, riskiest first (higher than the dotted line is better). Right: how "
    "many times more churners each tenth of customers contains than average.",
    "What drives churn (SHAP)": "Longer bars matter more to the model's scores. Each bar's "
    "percentage is that factor's share of the total.",
    "Calibration before and after": "Whether predicted chances match what happened. Points on "
    "the diagonal mean a predicted 30% really is about 30%.",
    "Precision-recall curve": "The trade-off between catching churners and wasting contacts. "
    "Higher and further right is better.",
}

INSIGHT_FIGURES: dict[str, str] = {
    "Targeting: cumulative gain and lift": "eval_gain_lift",
    "What drives churn (SHAP)": "shap_global_importance",
    "Calibration before and after": "business_calibration_before_after",
    "Precision-recall curve": "eval_pr_curve",
}


TIER_TABLE_COLUMNS: tuple[str, ...] = (
    "risk_tier",
    "customers",
    "mean_probability",
    "actual_churn_rate",
    "share_of_churners",
)
TIER_PERCENT_COLUMNS: tuple[str, ...] = (
    "mean_probability",
    "actual_churn_rate",
    "share_of_churners",
)


def tiers_view(tiers: pd.DataFrame) -> pd.DataFrame:
    """The risk-tier table as shown on the Insights tab: key columns, rates as percentages.

    Display only: the saved CSV is not changed. Rates become percentages rounded to one decimal,
    so every row shows the same precision.
    """
    out = tiers[[c for c in TIER_TABLE_COLUMNS if c in tiers.columns]].copy()
    for col in TIER_PERCENT_COLUMNS:
        if col in out.columns:
            out[col] = (out[col] * 100).round(1)
    return out


def load_insights(metrics_dir: Path = METRICS_DIR, figures_dir: Path = FIGURES_DIR) -> Insights:
    """Load whichever saved metrics and figures exist (missing ones are skipped)."""

    def _json(name: str) -> dict[str, Any]:
        p = metrics_dir / name
        return json.loads(p.read_text()) if p.exists() else {}

    def _csv(name: str, **kwargs: Any) -> pd.DataFrame | None:
        p = metrics_dir / name
        return pd.read_csv(p, **kwargs) if p.exists() else None

    figures = {
        title: figures_dir / f"{stem}.png"
        for title, stem in INSIGHT_FIGURES.items()
        if (figures_dir / f"{stem}.png").exists()
    }
    return Insights(
        model_summary=_json("model_summary.json"),
        business_summary=_json("business_summary.json"),
        tiers=_csv("risk_tiers.csv"),
        strategies=_csv("strategy_comparison.csv"),
        shap_importance=_csv("shap_importance.csv"),
        figures=figures,
    )


def headline_metrics(insights: Insights) -> dict[str, str]:
    """Formatted headline numbers for the metric cards (empty if not available)."""
    test = insights.model_summary.get("test", {})
    final, base = test.get("final", {}), test.get("baseline", {})
    strategies = insights.strategies
    out: dict[str, str] = {}
    if final:
        out["Test PR-AUC"] = f"{final['pr_auc']:.3f}"
        if base:
            out["vs baseline"] = f"{final['pr_auc'] - base['pr_auc']:+.3f}"
        out["Top-10% lift"] = f"{final['lift_top10']:.2f}x"
    if strategies is not None:
        model_row = strategies[strategies["strategy"] == "Model targeting"]
        if not model_row.empty:
            out["Profit / 1,000 customers"] = (
                f"{model_row['profit_per_1000_customers'].iloc[0]:,.0f}"
            )
    return out
