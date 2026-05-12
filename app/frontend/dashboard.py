import time
from datetime import datetime

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from app.backend.realtime.simulator import stream_transactions
from app.backend.utils.io import load_dataframe
from app.pipeline import run_training_pipeline


st.set_page_config(page_title="Fraud Intelligence SOC", layout="wide")


def _inject_dark_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(120deg, #070b14 0%, #0b1422 45%, #0c1628 100%); color: #e6efff; }
        .block-container { padding-top: 1.0rem; max-width: 97%; }
        .soc-panel { background: rgba(10,16,30,0.85); border: 1px solid #20304e; border-radius: 14px; padding: 14px; margin-bottom: 10px; }
        .kpi-card { background: radial-gradient(circle at top left, #152846 0%, #0d1729 85%); border: 1px solid #2a4063; border-radius: 14px; padding: 14px; }
        .kpi-title { color: #93accf; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }
        .kpi-value { color: #e8f1ff; font-size: 30px; font-weight: 700; }
        .kpi-delta { color: #2dd4bf; font-size: 12px; }
        .pulse-alert { color: #ff6b6b; font-weight: 700; animation: pulse 1.2s infinite; }
        @keyframes pulse { 0% { opacity: .35; } 50% { opacity: 1; } 100% { opacity: .35; } }
        h1, h2, h3, p, label, .st-emotion-cache-10trblm { color: #e6efff !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_historical_data() -> pd.DataFrame:
    try:
        df = load_dataframe("data/transactions_features.csv")
    except Exception:
        df, _ = run_training_pipeline()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


@st.cache_data
def get_ml_artifacts() -> dict:
    artifacts = {}
    try:
        artifacts["leaderboard"] = load_dataframe("models/model_leaderboard.csv")
        artifacts["roc"] = load_dataframe("models/roc_curve.csv")
        artifacts["cm"] = load_dataframe("models/confusion_matrices.csv")
        artifacts["fi"] = load_dataframe("models/feature_importance.csv")
    except Exception:
        run_training_pipeline()
        artifacts["leaderboard"] = load_dataframe("models/model_leaderboard.csv")
        artifacts["roc"] = load_dataframe("models/roc_curve.csv")
        artifacts["cm"] = load_dataframe("models/confusion_matrices.csv")
        artifacts["fi"] = load_dataframe("models/feature_importance.csv")
    return artifacts


def fetch_live_alerts(api_base_url: str, batch_size: int) -> pd.DataFrame:
    try:
        response = requests.get(
            f"{api_base_url}/realtime/simulated-alerts",
            params={"batch_size": batch_size},
            timeout=3.0,
        )
        response.raise_for_status()
        alerts = response.json().get("alerts", [])
        return pd.DataFrame(alerts)
    except Exception:
        fallback = stream_transactions(batch_size=batch_size)
        fallback["ml_fraud_probability"] = (fallback["amount"] / fallback["amount"].max()).clip(0, 1)
        fallback["risk_score"] = (fallback["ml_fraud_probability"] * 100).round(2)
        fallback["risk_level"] = pd.cut(
            fallback["risk_score"], bins=[-1, 40, 70, 100], labels=["Low Risk", "Medium Risk", "High Risk"]
        )
        return fallback[fallback["risk_level"] == "High Risk"]


def _kpi_card(title: str, value: str, delta: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-title">{title}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(df: pd.DataFrame, live_alerts_df: pd.DataFrame) -> None:
    transactions = len(df)
    high_risk = int((df["risk_level"].astype(str) == "High Risk").sum())
    avg_risk = float(df["risk_score"].mean())
    fraud_rate = float(df["is_fraud"].mean() * 100)
    live_alerts = len(live_alerts_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _kpi_card("Transactions", f"{transactions:,}", "Historical flow")
    with c2:
        _kpi_card("High Risk Cases", f"{high_risk:,}", "Priority investigations")
    with c3:
        _kpi_card("Avg Risk Score", f"{avg_risk:.1f}", "Model + rules blended")
    with c4:
        _kpi_card("Fraud Rate", f"{fraud_rate:.2f}%", "Labeled baseline")
    with c5:
        _kpi_card("Live Alerts", f"{live_alerts}", "Streaming window")


def render_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("SOC Filters")
    countries = st.sidebar.multiselect("Country", sorted(df["country"].dropna().unique().tolist()))
    channels = st.sidebar.multiselect("Channel", sorted(df["channel"].dropna().unique().tolist()))
    risk_levels = st.sidebar.multiselect(
        "Risk Level", ["Low Risk", "Medium Risk", "High Risk"], default=["Medium Risk", "High Risk"]
    )
    amount_range = st.sidebar.slider(
        "Transaction Amount",
        min_value=float(df["amount"].min()),
        max_value=float(df["amount"].max()),
        value=(float(df["amount"].quantile(0.1)), float(df["amount"].quantile(0.99))),
    )

    filtered = df.copy()
    if countries:
        filtered = filtered[filtered["country"].isin(countries)]
    if channels:
        filtered = filtered[filtered["channel"].isin(channels)]
    if risk_levels:
        filtered = filtered[filtered["risk_level"].astype(str).isin(risk_levels)]
    filtered = filtered[filtered["amount"].between(amount_range[0], amount_range[1])]
    return filtered


def render_charts(df: pd.DataFrame) -> None:
    left, right = st.columns((1.4, 1.0))

    with left:
        trend = (
            df.set_index("timestamp")
            .resample("6h")
            .agg(tx_volume=("tx_id", "count"), avg_risk=("risk_score", "mean"))
            .reset_index()
        )
        fig_trend = px.line(
            trend,
            x="timestamp",
            y=["tx_volume", "avg_risk"],
            title="Fraud Trends & Risk Pressure",
            template="plotly_dark",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        geo_sample = df.sample(min(1200, len(df)))
        fig_heat = px.density_mapbox(
            geo_sample,
            lat="latitude",
            lon="longitude",
            z="risk_score",
            radius=9,
            center={"lat": 10, "lon": 0},
            zoom=0,
            mapbox_style="carto-darkmatter",
            title="Fraud Risk Heatmap (Geo Intelligence)",
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with right:
        risk_dist = df["risk_level"].astype(str).value_counts().reset_index()
        risk_dist.columns = ["risk_level", "count"]
        fig_risk = px.pie(
            risk_dist,
            names="risk_level",
            values="count",
            hole=0.55,
            title="Risk Distribution",
            template="plotly_dark",
            color="risk_level",
            color_discrete_map={"Low Risk": "#2dd4bf", "Medium Risk": "#f59e0b", "High Risk": "#ef4444"},
        )
        st.plotly_chart(fig_risk, use_container_width=True)

        fig_anomaly = px.scatter(
            df.sample(min(900, len(df))),
            x="amount",
            y="ml_fraud_probability",
            color="risk_level",
            size="risk_score",
            hover_data=["tx_id", "user_id", "country", "device_type"],
            title="Anomaly Detection View",
            template="plotly_dark",
            color_discrete_map={"Low Risk": "#2dd4bf", "Medium Risk": "#f59e0b", "High Risk": "#ef4444"},
        )
        st.plotly_chart(fig_anomaly, use_container_width=True)


def render_live_alerts(live_alerts_df: pd.DataFrame) -> None:
    st.markdown('<div class="soc-panel">', unsafe_allow_html=True)
    st.subheader("Real-Time Fraud Alerts")
    st.markdown(
        f'<span class="pulse-alert">ALERT STREAM ACTIVE</span>  |  Last refresh: {datetime.now().strftime("%H:%M:%S")}',
        unsafe_allow_html=True,
    )

    if live_alerts_df.empty:
        st.info("No high-risk alerts detected in current stream window.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    view = live_alerts_df.copy()
    expected = ["tx_id", "user_id", "amount", "country", "device_type", "risk_score", "ml_fraud_probability"]
    existing_cols = [col for col in expected if col in view.columns]
    if "risk_score" in view.columns:
        view = view.sort_values("risk_score", ascending=False)

    styled = view[existing_cols].head(20).style.apply(
        lambda row: [
            "background-color: rgba(220,38,38,0.35); color: #fff;" if (col == "risk_score" and row[col] >= 75) else ""
            for col in row.index
        ],
        axis=1,
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_transaction_table(df: pd.DataFrame) -> None:
    st.subheader("Transaction Monitoring Console")
    monitor_cols = [
        "timestamp",
        "tx_id",
        "user_id",
        "country",
        "channel",
        "device_type",
        "amount",
        "ml_fraud_probability",
        "risk_score",
        "risk_level",
    ]
    view = df.sort_values("risk_score", ascending=False).head(200)[monitor_cols].copy()
    styled = view.style.apply(
        lambda row: [
            "background-color: rgba(220,38,38,0.35); color: #fff;" if row["risk_level"] == "High Risk" else ""
            for _ in row
        ],
        axis=1,
    )
    st.dataframe(styled, use_container_width=True, hide_index=True, height=390)


def render_ml_intelligence(artifacts: dict) -> None:
    st.subheader("Model Intelligence & Validation")
    left, right = st.columns((1.05, 1.2))

    with left:
        st.markdown("**Model Accuracy Comparison**")
        leaderboard = artifacts["leaderboard"].sort_values("roc_auc", ascending=False)
        st.dataframe(leaderboard, use_container_width=True, hide_index=True)

        st.markdown("**Confusion Matrix Overview**")
        cm_df = artifacts["cm"].copy()
        cm_long = cm_df.melt(id_vars=["model"], value_vars=["tn", "fp", "fn", "tp"], var_name="cell", value_name="count")
        fig_cm = px.bar(
            cm_long,
            x="model",
            y="count",
            color="cell",
            barmode="group",
            template="plotly_dark",
            title="Confusion Matrix Components by Model",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with right:
        st.markdown("**ROC Curves**")
        fig_roc = px.line(
            artifacts["roc"],
            x="fpr",
            y="tpr",
            color="model",
            template="plotly_dark",
            title="ROC Curve Comparison",
        )
        fig_roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color="gray", dash="dash"))
        st.plotly_chart(fig_roc, use_container_width=True)

        st.markdown("**Feature Importance (Top Drivers)**")
        fi = artifacts["fi"].copy()
        if not fi.empty:
            top_fi = (
                fi.sort_values(["model", "importance"], ascending=[True, False])
                .groupby("model")
                .head(10)
            )
            fig_fi = px.bar(
                top_fi,
                x="importance",
                y="feature",
                color="model",
                facet_col="model",
                template="plotly_dark",
                title="Top 10 Feature Importances per Model",
                orientation="h",
            )
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            st.info("Feature importance not available for current model set.")


def main() -> None:
    _inject_dark_theme()
    st.title("AI Fraud Detection & Risk Intelligence SOC")
    st.caption("Real-time fraud intelligence inspired by Stripe Radar, Chainalysis, CrowdStrike and SOC platforms.")

    api_base_url = st.sidebar.text_input("API Base URL", value="http://127.0.0.1:8000")
    refresh_seconds = st.sidebar.slider("Real-Time Refresh (seconds)", min_value=2, max_value=20, value=6)
    batch_size = st.sidebar.slider("Streaming Batch Size", min_value=10, max_value=100, value=30, step=5)
    auto_refresh = st.sidebar.toggle("Auto Refresh Alerts", value=True)

    historical_df = get_historical_data()
    artifacts = get_ml_artifacts()
    filtered_df = render_filters(historical_df)
    live_alerts_df = fetch_live_alerts(api_base_url=api_base_url, batch_size=batch_size)

    render_kpis(filtered_df, live_alerts_df)
    render_live_alerts(live_alerts_df)
    render_charts(filtered_df)
    render_ml_intelligence(artifacts)
    render_transaction_table(filtered_df)

    if auto_refresh:
        time.sleep(refresh_seconds)
        st.rerun()


if __name__ == "__main__":
    main()
