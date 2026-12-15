import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Retail customer insights", layout="wide")

BASE = Path(__file__).parent
MODELS, DATA = BASE / "models", BASE / "data"


@st.cache_resource
def load_artifacts():
    meta = json.loads((MODELS / "model_meta.json").read_text())
    model = joblib.load(MODELS / "repeat_purchase_model.joblib")
    seg_model = joblib.load(MODELS / "segment_model.joblib")
    return meta, model, seg_model


@st.cache_data
def load_tables():
    scores = pd.read_csv(DATA / "customer_scores.csv")
    comparison = pd.read_csv(MODELS / "comparison.csv", index_col=0)
    lift = pd.read_csv(MODELS / "lift.csv")
    return scores, comparison, lift


try:
    meta, model, seg_model = load_artifacts()
    scores, comparison, lift = load_tables()
except FileNotFoundError as err:
    st.error(f"Missing file: {err.filename}. Run both notebooks, then restart the app.")
    st.stop()

THRESHOLD = meta["threshold"]
SEGMENTS = {int(k): v for k, v in meta["segment_names"].items()}

st.title("Retail customer insights")
st.caption(f"Scores as of {meta['analysis_date']}. Model: {meta['final_model']}.")

tab_predict, tab_segments, tab_contact, tab_model = st.tabs(
    ["Predict a customer", "Segments", "Who to contact", "Model performance"]
)

with tab_predict:
    st.subheader("Will this customer order again in the next 90 days?")
    left, right = st.columns(2)
    recency = left.number_input("Days since last order", 0, 800, 30, 1)
    tenure = left.number_input("Days since first order", 0, 800, 240, 1)
    frequency = left.number_input("Total orders", 1, 500, 6, 1)
    monetary = left.number_input("Total spend (£)", 1.0, 1_000_000.0, 2500.0, 100.0)
    items = left.number_input("Average items per order", 1.0, 5000.0, 150.0, 10.0)
    orders30 = right.number_input("Orders in the last 30 days", 0, 100, 0, 1)
    orders90 = right.number_input("Orders in the last 90 days", 0, 200, 1, 1)
    spend90 = right.number_input("Spend in the last 90 days (£)", 0.0, 1_000_000.0, 400.0, 50.0)
    spend_prev = right.number_input("Spend in the 90 days before that (£)", 0.0, 1_000_000.0, 600.0, 50.0)
    cancelled = right.number_input("Cancelled orders", 0, 100, 0, 1)

    problems = []
    if tenure < recency:
        problems.append("Days since first order cannot be smaller than days since last order.")
    if orders90 > frequency:
        problems.append("Orders in the last 90 days cannot exceed total orders.")
    if orders30 > orders90:
        problems.append("Orders in the last 30 days cannot exceed orders in the last 90 days.")
    if spend90 > monetary:
        problems.append("Spend in the last 90 days cannot exceed total spend.")

    if problems:
        for message in problems:
            st.warning(message)
    else:
        gap = (tenure - recency) / (frequency - 1) if frequency > 1 else np.nan
        row = {
            "recency_days": recency,
            "frequency": frequency,
            "monetary": monetary,
            "avg_order_value": monetary / frequency,
            "tenure_days": tenure,
            "orders_last_90d": orders90,
            "spend_last_90d": spend90,
            "orders_last_30d": orders30,
            "spend_prev_90d": spend_prev,
            "spend_trend": (spend90 - spend_prev) / (spend90 + spend_prev + 1),
            "avg_gap_days": gap,
            "overdue_ratio": recency / max(gap, 1) if frequency > 1 else np.nan,
            "avg_items_per_order": items,
            "return_rate": cancelled / frequency,
        }
        X = pd.DataFrame([row])[meta["features"]]
        probability = float(model.predict_proba(X)[0, 1])
        segment_id = int(seg_model.predict(pd.DataFrame([[recency, frequency, monetary]], columns=meta["rfm_cols"]))[0])

        st.divider()
        a, b, c = st.columns(3)
        a.metric("Chance of ordering again", f"{probability:.0%}")
        b.metric("Prediction", "Likely to order" if probability >= THRESHOLD else "Unlikely to order")
        c.metric("Segment", SEGMENTS[segment_id])
        st.progress(probability)
        st.caption(f"A customer is predicted to order when the chance is at least {THRESHOLD:.0%}.")

with tab_segments:
    profile = (
        scores.groupby("segment_name")
        .agg(
            customers=("CustomerID", "count"),
            avg_days_since_order=("recency_days", "mean"),
            avg_orders=("frequency", "mean"),
            avg_spend=("monetary", "mean"),
            avg_repeat_chance=("p_repeat_90d", "mean"),
        )
        .round(2)
        .sort_values("avg_spend", ascending=False)
    )
    st.dataframe(profile)
    left, right = st.columns(2)
    left.bar_chart(profile["customers"])
    sample = scores.sample(min(len(scores), 3000), random_state=1).assign(
        log_orders=lambda d: np.log1p(d["frequency"]),
        log_spend=lambda d: np.log1p(d["monetary"]),
    )
    right.scatter_chart(sample, x="log_orders", y="log_spend", color="segment_name")

with tab_contact:
    mode = st.radio(
        "List",
        ["Most likely to order again", "Win-back targets (high spend, low chance)"],
        horizontal=True,
    )
    all_segments = sorted(scores["segment_name"].unique())
    chosen = st.multiselect("Segments", all_segments, default=all_segments)
    top_n = st.slider("Customers to show", 10, 500, 100, 10)

    pool = scores[scores["segment_name"].isin(chosen)]
    if mode.startswith("Most"):
        view = pool.sort_values("p_repeat_90d", ascending=False)
    else:
        view = pool[pool["p_repeat_90d"] < THRESHOLD].sort_values("monetary", ascending=False)
    view = view.head(top_n)[["CustomerID", "segment_name", "p_repeat_90d", "recency_days", "frequency", "monetary"]]

    st.dataframe(view.round({"p_repeat_90d": 3, "monetary": 0}), hide_index=True)
    st.download_button("Download CSV", view.to_csv(index=False).encode("utf-8"), "customers.csv", "text/csv")

with tab_model:
    metrics = meta["test_metrics"]
    cols = st.columns(4)
    cols[0].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    cols[1].metric("Precision", f"{metrics['precision']:.3f}")
    cols[2].metric("Recall", f"{metrics['recall']:.3f}")
    cols[3].metric("F1", f"{metrics['f1']:.3f}")

    st.subheader("Model comparison on the test set")
    st.caption("Table rows use a 0.5 cutoff, except the recency rule, which uses its own tuned cutoff. The tiles above use the app threshold.")
    st.dataframe(comparison.round(3))

    st.subheader("Lift: contacting the top-scored customers")
    left, right = st.columns(2)
    left.dataframe(lift, hide_index=True)
    right.bar_chart(lift.set_index("top_share_contacted_%")["repeat_buyers_captured_%"])
