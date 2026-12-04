"""Global and per-customer SHAP explanations for the final tree model.

SHAP values are in log-odds (the model's margin) and add up exactly to the prediction:
``base_value + sum(shap_values) = logit(churn probability)``.

One-hot columns are summed back into their original feature (e.g. the three
``Contract_*`` columns become one "Contract" effect), so explanations read as
"Contract = Month-to-month" rather than "Contract_Two year = 0". Summing is exact
because SHAP values are additive.
"""

from __future__ import annotations

from collections.abc import Collection

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.features.build_features import add_features  # noqa: E402
from src.features.pipeline import CATEGORICAL_FEATURES  # noqa: E402

# Units shown next to numeric values in customer-facing reasons.
UNITS: dict[str, str] = {"tenure": " months", "MonthlyCharges": "/month", "TotalCharges": " total"}


# Plain names for the dataset's column names, for anything a customer-facing screen shows.
FEATURE_LABELS: dict[str, str] = {
    "tenure": "Tenure",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "Contract": "Contract",
    "PaymentMethod": "Payment method",
    "PaperlessBilling": "Paperless billing",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
}
_YES_NO: dict[str, str] = {"0": "No", "1": "Yes"}

# Columns that are never shown to a person as a reason for a score. Gender is not something a
# retention team can act on and should not be presented as why a customer is at risk. The model
# still uses it (the fairness audit in src/models/fairness.py reports its effect); this only
# controls what is displayed.
HIDDEN_FROM_REASONS: frozenset[str] = frozenset({"gender"})


def pretty_reason(reason: str) -> str:
    """Reword ``"PaymentMethod = Electronic check"`` as ``"Payment method: Electronic check"``.

    Text that is not in ``feature = value`` form (an empty reason, say) is returned unchanged,
    and a column with no entry in :data:`FEATURE_LABELS` keeps its own name.
    """
    feature, sep, value = reason.partition(" = ")
    if not sep:
        return reason
    feature, value = feature.strip(), value.strip()
    if feature == "SeniorCitizen":
        value = _YES_NO.get(value, value)
    return f"{FEATURE_LABELS.get(feature, feature)}: {value}"


def original_feature(col: str) -> str:
    """Map a transformed column name back to its source feature.

    ``num__tenure`` -> ``tenure``; ``cat__Contract_Month-to-month`` -> ``Contract``;
    ``cat__tenure_band_0-6`` -> ``tenure_band`` (longest matching categorical prefix wins).
    """
    prefix, _, rest = col.partition("__")
    if prefix != "cat":
        return rest or col
    matches = [c for c in CATEGORICAL_FEATURES if rest.startswith(f"{c}_")]
    return max(matches, key=len) if matches else rest


def compute_shap(pipeline: Pipeline, X: pd.DataFrame) -> shap.Explanation:
    """SHAP values for every row of ``X`` on the pipeline's transformed features.

    Args:
        pipeline: Fitted ``Pipeline([("prep", ...), ("model", model)])`` where the model is a
            boosted tree model (XGBoost, LightGBM) or a logistic regression. Values are in
            log-odds either way. For a logistic regression the baseline is the mean of ``X``
            (the rows being explained).
        X: Raw feature rows (as passed to ``pipeline.predict_proba``).

    Returns:
        A :class:`shap.Explanation` with one column per transformed feature.

    Raises:
        TypeError: If the model is a random forest, whose SHAP values are in probability space
            and would break the log-odds contract that downstream code relies on.
    """
    Xt = pipeline.named_steps["prep"].transform(X)
    model = pipeline.named_steps["model"]
    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, Xt)(Xt)
    if isinstance(model, RandomForestClassifier):
        raise TypeError("SHAP for random forests is in probability space; use XGBoost or LogReg")
    return shap.TreeExplainer(model)(Xt)


def group_shap(sv: shap.Explanation) -> pd.DataFrame:
    """Sum SHAP values of transformed columns into their original features.

    Returns:
        DataFrame (rows = customers, columns = original features) of log-odds contributions.
    """
    values = pd.DataFrame(sv.values, columns=sv.feature_names)
    groups = [original_feature(c) for c in values.columns]
    return values.T.groupby(groups, sort=False).sum().T


def global_importance(grouped: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per original feature, plus the share of total importance."""
    imp = grouped.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"mean_abs_shap": imp, "share": imp / imp.sum()})


def _display_values(X: pd.DataFrame) -> pd.DataFrame:
    """Raw (human-readable) values for every original feature, engineered ones included."""
    return add_features(X).reset_index(drop=True)


def _format_value(feature: str, value: object) -> str:
    if isinstance(value, (int, float, np.integer, np.floating)) and feature in UNITS:
        unit = UNITS[feature]
        if unit == " months" and round(float(value)) == 1:
            unit = " month"
        return f"{value:,.0f}{unit}"
    return str(value)


def top_reasons(
    grouped: pd.DataFrame,
    X: pd.DataFrame,
    k: int = 3,
    hidden: Collection[str] = HIDDEN_FROM_REASONS,
) -> list[list[str]]:
    """Top ``k`` risk-increasing reasons per customer, in plain language.

    Only features that push churn risk **up** (positive SHAP) count as reasons. Columns in
    ``hidden`` (gender, by default) are skipped, so the reasons come from the next-strongest
    factors instead.

    Args:
        grouped: Output of :func:`group_shap`, aligned row-by-row with ``X``.
        X: The same raw rows used to compute the SHAP values.
        k: Number of reasons per customer.
        hidden: Columns never to name as a reason; pass ``()`` to allow every column.

    Returns:
        One list per customer, e.g. ``["Contract = Month-to-month", "tenure = 2 months"]``.
    """
    shown = _display_values(X)[list(grouped.columns)].to_numpy(dtype=object)
    names = list(grouped.columns)
    values = grouped.to_numpy(dtype=float).copy()
    for j, name in enumerate(names):
        if name in hidden:
            values[:, j] = -np.inf  # can never rank, and is not positive
    # One sort for every customer at once (this used to sort each row with pandas, which took
    # about 0.6 ms a row). Only positive values count, strongest first, ties by column order.
    order = np.argsort(-values, axis=1, kind="stable")[:, :k]
    positive = np.take_along_axis(values, order, axis=1) > 0
    reasons: list[list[str]] = []
    for i in range(len(values)):
        reasons.append(
            [
                f"{names[j]} = {_format_value(names[j], shown[i, j])}"
                for j, keep in zip(order[i], positive[i], strict=True)
                if keep
            ]
        )
    return reasons


def plot_global_importance(importance: pd.DataFrame, top_n: int = 15) -> Figure:
    """Horizontal bar chart of mean |SHAP| per original feature."""
    top = importance.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(top) + 1.2))
    ax.barh(top.index, top["mean_abs_shap"])
    for y, (v, share) in enumerate(zip(top["mean_abs_shap"], top["share"], strict=True)):
        ax.annotate(f" {share:.0%}", (v, y), va="center", fontsize=8)
    ax.set(xlabel="Mean |SHAP| (log-odds)", title="Global feature importance (SHAP)")
    return fig


def plot_beeswarm(sv: shap.Explanation, max_display: int = 15) -> Figure:
    """SHAP beeswarm on transformed features (direction and spread of each effect)."""
    names = [n.split("__", 1)[-1] for n in sv.feature_names]
    renamed = shap.Explanation(
        values=sv.values, base_values=sv.base_values, data=sv.data, feature_names=names
    )
    shap.plots.beeswarm(renamed, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 0.4 * max_display + 1.5)
    plt.title("SHAP beeswarm (red = high feature value)")
    return fig


def plot_customer_waterfall(
    grouped: pd.DataFrame,
    X: pd.DataFrame,
    base_value: float,
    row: int,
    max_display: int = 10,
    title: str = "",
    pretty_labels: bool = False,
) -> Figure:
    """Waterfall of one customer's grouped SHAP values, labelled with their raw values.

    ``pretty_labels`` words the labels for people ("Payment method: Electronic check"); the
    default keeps the column names the saved report figures use.
    """
    shown = _display_values(X)
    values = grouped.iloc[row]
    labels = [f"{f} = {_format_value(f, shown.at[row, f])}" for f in values.index]
    if pretty_labels:
        labels = [pretty_reason(label) for label in labels]
    exp = shap.Explanation(values=values.to_numpy(), base_values=base_value, feature_names=labels)
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 0.45 * max_display + 1.5)
    if title:
        plt.title(title)
    return fig
