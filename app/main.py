"""Elliptic Sentinel: artifact-backed research dashboard."""

import json
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import load_prediction_resources, predict_transaction


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

FILES = {
    "XGBoost": ARTIFACTS / "xgboost_baseline_metrics.json",
    "GCN": ARTIFACTS / "gcn" / "evaluation" / "five_seed_evaluation_summary.json",
    "GraphSAGE": ARTIFACTS / "gnn" / "five_seed_evaluation_summary.json",
}


st.set_page_config(
    page_title="Elliptic Sentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Presentation only: all metrics and predictions continue to use existing artifacts.
DASHBOARD_CSS = """
<style>
.stApp {background: #0b1220;}
[data-testid="stHeader"] {background: rgba(11,18,32,.93);}
[data-testid="stMainBlockContainer"] {max-width: 1460px; padding: 2rem 2.8rem 3rem;}
[data-testid="stSidebar"] {background: #101b2e; border-right: 1px solid #25344a;}
[data-testid="stSidebarContent"] {padding: 1.6rem 1rem;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .35rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: .62rem .75rem; border-radius: 9px;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: #20374a; color: #8af3dd;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background: #192b40;}
[data-testid="stMarkdownContainer"] p {line-height: 1.6;}
[data-testid="stHeadingWithActionElements"] h2, [data-testid="stHeadingWithActionElements"] h3 {letter-spacing: -.025em;}
[data-testid="stMetric"] {background: #132135; border: 1px solid #263b50; border-radius: 12px; padding: 1rem 1.15rem; min-height: 110px;}
[data-testid="stMetricLabel"] {color: #9cb1c9;}
[data-testid="stMetricValue"] {color: #ecf7ff; font-weight: 650; letter-spacing: -.04em;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color: #263b50; border-radius: 13px; background: #111d30;}
[data-testid="stDataFrame"] {border-radius: 10px;}
[data-testid="stTextInput"] input {border-radius: 8px; font-variant-numeric: tabular-nums;}
.stButton button {border-radius: 9px; font-weight: 650; min-height: 2.75rem;}
.es-hero {position: relative; overflow: hidden; border: 1px solid #294759; border-radius: 18px;
 padding: clamp(1.5rem,3.4vw,3rem); margin-bottom: .8rem;
 background: radial-gradient(ellipse at 96% 5%, #145851 0%, transparent 48%), linear-gradient(118deg,#15263c,#102337 62%,#15333d);}
.es-hero:after {content:""; pointer-events:none; position:absolute; inset:0; opacity:.13;
 background-image:linear-gradient(#81c6c8 1px,transparent 1px),linear-gradient(90deg,#81c6c8 1px,transparent 1px);background-size:36px 36px;
 mask-image:linear-gradient(90deg,transparent 35%,black);}
.es-hero > * {position:relative; z-index:1;}
.es-kicker {color:#77e4cf; font-weight:650; font-size:.76rem; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.65rem;}
.es-hero h1 {color:#f3fbff !important; font-size:clamp(2.05rem,4.3vw,3.55rem); letter-spacing:-.055em; line-height:1.07; margin:0 0 .7rem; padding:0;}
.es-hero p {color:#c0d5e4; max-width:780px; font-size:1.02rem; margin:0;}
.es-brand {display:flex; align-items:center; gap:.75rem; margin:.35rem 0 1.4rem;}
.es-mark {display:grid; place-items:center; width:39px; height:39px; border-radius:10px; color:#84f3d9; background:#173e40; border:1px solid #3b837b; font-weight:800; font-size:.9rem;}
.es-name {color:#f4faff; font-weight:750; font-size:1.08rem; letter-spacing:-.035em;}
.es-sub {color:#93aabd; font-size:.76rem; margin-top:.1rem;}
.es-chart {display:grid; gap:1rem; padding:.25rem 0 .5rem;}
.es-bar-label {display:flex; justify-content:space-between; gap:.8rem; color:#c6d7e6; font-size:.86rem; margin-bottom:.35rem;}
.es-bar-label strong {color:#edf8ff; font-variant-numeric:tabular-nums;}
.es-track {display:flex; width:100%; height:11px; background:#293a50; border-radius:999px; overflow:hidden;}
.es-fill {display:block; height:100%; background:#46d6bd;}
.es-fill.secondary {background:#77a5ee;}
.es-legend {display:flex; flex-wrap:wrap; gap:1rem; color:#b0c3d4; font-size:.76rem; margin:.8rem 0 .2rem;}
.es-dot {display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;}
.es-dot.teal {background:#46d6bd;} .es-dot.blue {background:#77a5ee;}
.es-model {border:1px solid #2b4058; border-radius:12px; padding:1.15rem; background:#142237; height:100%; min-height:187px;}
.es-model h3 {font-size:1.05rem; color:#eff8ff; padding:0; margin:0 0 .6rem; letter-spacing:-.02em;}
.es-model p {color:#b5c8da; font-size:.89rem; margin:0 0 .8rem;}
.es-model small {color:#7ee1cd; font-size:.76rem; font-weight:600;}
.es-comparison {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1.5rem; margin:.5rem 0 1rem;}
.es-comparison h4 {color:#eaf5ff;font-size:1rem; padding:0;margin:0 0 .75rem;}
@media(max-width:760px) {
 [data-testid="stMainBlockContainer"] {padding:1.1rem 1rem 2rem;}
 .es-comparison {grid-template-columns:1fr;}
 .es-hero {border-radius:12px;}
 .es-model {min-height:0;}
}
</style>
"""


def page_header(title: str, description: str, kicker: str = "Elliptic Sentinel"):
    st.markdown(
        f'<section class="es-hero"><div class="es-kicker">{escape(kicker)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></section>',
        unsafe_allow_html=True,
    )


def chart_bar(label: str, value: float, display: str, color: str = "") -> str:
    width = max(0.0, min(100.0, value * 100))
    return (
        f'<div><div class="es-bar-label"><span>{escape(label)}</span>'
        f'<strong>{escape(display)}</strong></div>'
        f'<div class="es-track" aria-hidden="true"><span class="es-fill {color}" '
        f'style="width:{width:.3f}%"></span></div></div>'
    )


def ranking_chart(xgb: dict, gcn: dict, sage: dict):
    # Render mean values from the same saved artifacts as the detailed table.
    panels = []
    for metric, title in [("average_precision", "Average precision (AP)"), ("roc_auc", "ROC-AUC")]:
        bars = []
        for name, value in [
            ("XGBoost", float(xgb[metric])),
            ("GCN", metric_value(gcn, "f1_threshold_metrics_mean_and_std", metric)[0]),
            ("GraphSAGE", metric_value(sage, "f1_threshold_metrics_mean_and_std", metric)[0]),
        ]:
            bars.append(chart_bar(name, value, f"{value:.3f}", "secondary" if name == "XGBoost" else ""))
        panels.append(f'<div><h4>{title}</h4><div class="es-chart">{"".join(bars)}</div></div>')
    st.markdown(f'<div class="es-comparison">{"".join(panels)}</div>', unsafe_allow_html=True)
    st.caption("Bars show reported means on a 0–1 scale. Standard deviations and run counts are in the table below.")


@st.cache_data
def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_artifacts() -> dict:
    results = {}
    for name, path in FILES.items():
        if not path.exists():
            st.error(f"Required evaluation artifact not found: {path.relative_to(ROOT)}")
            st.stop()
        try:
            results[name] = load_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            st.error(f"Could not read {name} evaluation results: {exc}")
            st.stop()
    return results


def metric_value(summary: dict, section: str, metric: str) -> tuple[float, float]:
    item = summary["test_evaluation"][section][metric]
    return float(item["mean"]), float(item.get("standard_deviation", 0.0))


def fmt_percent(value: float) -> str:
    return f"{value:.2%}"


def fmt_mean_std(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def show_metric_card(label: str, value: str, help_text: str | None = None):
    st.metric(label=label, value=value, help=help_text)


def overview(data: dict):
    page_header(
        "Elliptic Sentinel",
        "Graph-based cryptocurrency fraud detection. Explore transaction risk, "
        "temporal evaluation and model performance on the Elliptic Bitcoin dataset.",
        "Blockchain risk research",
    )
    st.subheader("Dataset at a glance")

    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["Transactions", "Directed edges", "Time steps", "Features"],
        ["203,769", "234,355", "49", "165"],
    ):
        with col:
            show_metric_card(label, value)

    st.subheader("Temporal evaluation split")

    split_data = pd.DataFrame(
        {
            "Split": ["Training", "Validation", "Test"],
            "Time steps": ["1–29", "30–34", "35–49"],
            "Transactions": [120804, 15461, 67504],
            "Labelled transactions": [26381, 3513, 16670],
            "Unknown labels": [94423, 11948, 50834],
        }
    )
    chart_col, table_col = st.columns([1, 1.65], gap="large")
    with chart_col:
        with st.container(border=True):
            st.markdown("**Transactions by period**")
            bars = []
            total = int(split_data["Transactions"].sum())
            for _, row in split_data.iterrows():
                bars.append(chart_bar(
                    f"{row['Split']} · {row['Time steps']}",
                    int(row["Transactions"]) / total,
                    f"{int(row['Transactions']):,}",
                ))
            st.markdown(f'<div class="es-chart">{"".join(bars)}</div>', unsafe_allow_html=True)
            st.caption("Bar length represents the share of all transactions.")
    with table_col:
        with st.container(border=True):
            st.markdown("**Label coverage by split**")
            st.dataframe(split_data, use_container_width=True, hide_index=True)

    st.caption(
        "Unknown-label transactions remain part of the graph context but are "
        "excluded from supervised metric calculations."
    )

    st.divider()
    st.subheader("Models evaluated")

    model_cols = st.columns(3)
    descriptions = [
        (
            "XGBoost baseline",
            "A gradient-boosted tree baseline using transaction features. "
            "The reported baseline uses the selected first boosting tree.",
            "One evaluation run",
        ),
        (
            "GCN",
            "A two-layer Graph Convolutional Network evaluated on an "
            "undirected graph.",
            "Five random seeds",
        ),
        (
            "Directed GraphSAGE",
            "A directed message-passing model using incoming/outgoing "
            "neighbour information and degree features.",
            "Five random seeds",
        ),
    ]

    for col, (name, description, runs) in zip(model_cols, descriptions):
        with col:
            st.markdown(
                f'<div class="es-model"><h3>{escape(name)}</h3>'
                f'<p>{escape(description)}</p><small>{escape(runs)}</small></div>',
                unsafe_allow_html=True,
            )


def model_comparison(data: dict):
    page_header(
        "Model performance",
        "Experimental test-period results for time steps 35–49. "
        "GCN and GraphSAGE are reported across five seeds; XGBoost is a single run.",
    )

    xgb = data["XGBoost"]
    gcn = data["GCN"]
    sage = data["GraphSAGE"]

    st.subheader("Ranking performance")
    with st.container(border=True):
        ranking_chart(xgb, gcn, sage)

    rows = []
    for name, summary in [("GCN", gcn), ("GraphSAGE", sage)]:
        section = "f1_threshold_metrics_mean_and_std"
        ap, ap_sd = metric_value(summary, section, "average_precision")
        auc, auc_sd = metric_value(summary, section, "roc_auc")
        rows.append(
            {
                "Model": name,
                "Average precision (AP)": fmt_mean_std(ap, ap_sd),
                "ROC-AUC": fmt_mean_std(auc, auc_sd),
                "Evaluation runs": "5 seeds",
            }
        )

    rows.append(
        {
            "Model": "XGBoost",
            "Average precision (AP)": f"{xgb['average_precision']:.3f}",
            "ROC-AUC": f"{xgb['roc_auc']:.3f}",
            "Evaluation runs": "1 run",
        }
    )

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "AP and ROC-AUC assess ranking quality. XGBoost is a single run, "
        "whereas GCN and GraphSAGE are five-seed summaries; this is not an "
        "equal-repetition comparison."
    )

    st.divider()
    st.subheader("Validation-selected F1 threshold")

    threshold_rows = [
        {
            "Model": "XGBoost",
            "Accuracy": fmt_percent(xgb["accuracy"]),
            "Precision": fmt_percent(xgb["precision"]),
            "Recall": fmt_percent(xgb["recall"]),
            "F1": fmt_percent(xgb["f1"]),
        }
    ]

    for name, summary in [("GCN", gcn), ("GraphSAGE", sage)]:
        section = "f1_threshold_metrics_mean_and_std"
        values = {}
        for metric in ["accuracy", "precision", "recall", "f1"]:
            mean, std = metric_value(summary, section, metric)
            values[metric] = fmt_mean_std(mean, std)
        threshold_rows.append(
            {
                "Model": name,
                "Accuracy": values["accuracy"],
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1": values["f1"],
            }
        )

    st.dataframe(
        pd.DataFrame(threshold_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Each model's F1 threshold was selected using labelled validation "
        "targets. The threshold was then frozen for test evaluation."
    )

    st.divider()
    st.subheader("Fixed-capacity investigation: top 1%")

    capacity_rows = []
    for name, summary in [("GCN", gcn), ("GraphSAGE", sage)]:
        section = "capacity_metrics_mean_and_std"
        precision, precision_sd = metric_value(summary, section, "precision")
        recall, recall_sd = metric_value(summary, section, "recall")
        f1, f1_sd = metric_value(summary, section, "f1")
        alerts, alerts_sd = metric_value(summary, section, "alert_count")

        capacity_rows.append(
            {
                "Model": name,
                "Labelled-alert precision": fmt_mean_std(
                    precision, precision_sd
                ),
                "Recall": fmt_mean_std(recall, recall_sd),
                "F1": fmt_mean_std(f1, f1_sd),
                "Labelled alerts": fmt_mean_std(alerts, alerts_sd),
                "Selected transactions": "676 / seed",
            }
        )

    capacity_rows.append(
        {
            "Model": "XGBoost",
            "Labelled-alert precision": "0.000",
            "Recall": "0.000",
            "F1": "0.000",
            "Labelled alerts": "42",
            "Selected transactions": "676",
        }
    )

    st.dataframe(
        pd.DataFrame(capacity_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "Capacity precision is calculated among selected transactions with "
        "known labels only. Transactions with unknown labels are excluded, "
        "not counted as false positives. Therefore, labelled-alert precision "
        "is not precision across all 676 selected transactions. The XGBoost "
        "top-1% result is its separately audited first-tree ranking result."
    )

    st.markdown(
        """
        **How to interpret the comparison**

        - XGBoost has the strongest reported AP and ROC-AUC in this experiment.
        - GCN has stronger mean precision and recall under the fixed top-1%
          capacity policy than the other reported models.
        - GraphSAGE has a different precision/recall trade-off and uses
          directed message passing.
        - There is no single winner independent of the operational objective.
        """
    )


def methodology(data: dict):
    page_header(
        "Methodology & limitations",
        "Understand the temporal evaluation, calibration protocol and limitations of this research prototype.",
    )

    st.subheader("Evaluation design")
    st.markdown(
        """
        - **Dataset:** Elliptic Bitcoin transaction graph.
        - **Labels:** illicit = 1, licit = 0, unknown = -1.
        - **Temporal split:** training on time steps 1–29, validation on
          30–34, and test on 35–49.
        - **Feature scaling:** scaler fitted on training rows only.
        - **Unknown labels:** retained as graph context but excluded from
          supervised targets and reported classification metrics.
        - **Capacity policy:** deterministic top 1% ranking, selected without
          using labels, with ascending transaction ID as the tie-break.
        """
    )

    st.subheader("Important interpretation limits")
    st.warning(
        "Test-period results are exploratory. Test data was inspected during "
        "development, so these results are not from an untouched holdout."
    )

    st.markdown(
        """
        **Not a live transaction-scoring service**

        The current dashboard presents saved evaluation artifacts. The
        experiment evaluates transactions in period-level graph views; it
        should not be interpreted as a validated real-time or online
        transaction prediction service.

        **Source-level information leakage risk**

        Fitting the scaler on training rows does not, by itself, prove that
        every source feature is free from global or future information.
        Aggregated source features require careful interpretation.

        **Model comparison caveats**

        XGBoost is represented by one reported run, while GCN and GraphSAGE
        use five seeds. Model architecture, graph direction, degree features,
        and evaluation variability differ. The results should be read as
        experimental evidence, not a definitive production ranking.
        """
    )

    st.subheader("Saved evaluation status")
    status_rows = []
    for name, summary in data.items():
        status_rows.append(
            {
                "Model": name,
                "Evaluation status": summary.get(
                    "evaluation_status", "not specified"
                ),
                "Test status": summary.get(
                    "test_status",
                    summary.get("evaluation_status", "not specified"),
                ),
            }
        )
    st.dataframe(
        pd.DataFrame(status_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Capacity selection policy")
    for name in ["GCN", "GraphSAGE"]:
        policy = data[name].get("capacity_policy", {})
        with st.expander(f"{name} policy"):
            st.json(policy)

    st.caption(
        "This is a research prototype and should not be used to make "
        "financial, compliance, or law-enforcement decisions."
    )


@st.cache_resource(show_spinner="Loading the trained GraphSAGE model...")
def get_prediction_resources():
    return load_prediction_resources()


@st.cache_data(show_spinner=False)
def get_cached_prediction(transaction_id: int) -> dict:
    graph, model, threshold = get_prediction_resources()
    return predict_transaction(graph, model, threshold, transaction_id)


def transaction_prediction():
    page_header(
        "Transaction prediction",
        "Look up a transaction from the original Elliptic dataset and obtain a "
        "retrospective GraphSAGE prediction.",
    )

    st.info(
        "Enter a transaction ID from the Elliptic dataset. "
        "This feature predicts transactions in the existing dataset; "
        "it does not score new or live blockchain transactions."
    )

    transaction_id_text = st.text_input(
        "Transaction ID",
        placeholder="e.g. 299044844",
        help="Enter the transaction ID exactly as it appears in the dataset.",
    )

    if st.button("Predict transaction", type="primary"):
        if not transaction_id_text.strip():
            st.warning("Please enter a transaction ID.")
            return

        try:
            transaction_id = int(transaction_id_text.strip())
            if transaction_id < 0:
                st.warning("Transaction ID must be a non-negative integer.")
                return

            with st.spinner("Looking up transaction and generating prediction..."):
                result = get_cached_prediction(transaction_id)

        except ValueError as exc:
            st.error(str(exc))
            return
        except (FileNotFoundError, KeyError, RuntimeError) as exc:
            st.error(f"Could not generate the prediction: {exc}")
            return

        st.subheader("Prediction result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Predicted class", result["predicted_class"])

        with col2:
            st.metric(
                "Illicit probability",
                f"{result['probability']:.4%}",
            )

        st.progress(result["probability"])

        details = st.columns(3)
        details[0].metric("Time step", result["time_step"])
        details[1].metric("Dataset split", result["split"].title())
        details[2].metric(
            "Classification threshold",
            f"{result['threshold']:.4f}",
        )

        st.markdown("**Transaction details**")
        st.write(f"Transaction ID: `{result['transaction_id']}`")
        st.write(f"Actual dataset label: **{result['actual_class']}**")

        if result["actual_label"] == -1:
            st.info(
                "This transaction has an unknown ground-truth label "
                "in the dataset, so its prediction cannot be directly "
                "verified against a known label."
            )
        elif result["predicted_label"] == result["actual_label"]:
            st.success("The prediction matches the known dataset label.")
        else:
            st.warning("The prediction differs from the known dataset label.")

        st.caption(
            "Prediction uses the saved seed-42 Directed GraphSAGE model "
            "and its validation-selected F1 threshold. An individual "
            "prediction is not evidence of overall model accuracy."
        )


def main():
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
    data = load_artifacts()

    with st.sidebar:
        st.markdown(
            '<div class="es-brand"><div class="es-mark">ES</div><div>'
            '<div class="es-name">Elliptic Sentinel</div>'
            '<div class="es-sub">Blockchain research dashboard</div></div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Model performance",
                "Methodology & limitations",
                "Transaction Prediction",
            ],
        )
        st.divider()
        st.markdown("**Research prototype**")
        st.caption("Evaluation artifacts · Elliptic dataset only. No live blockchain scoring.")

    if page == "Overview":
        overview(data)
    elif page == "Model performance":
        model_comparison(data)
    elif page == "Methodology & limitations":
        methodology(data)
    else:
        transaction_prediction()

    st.divider()
    st.caption(
        "Elliptic Sentinel · Experimental research prototype · "
        "Metrics loaded from local evaluation artifacts"
    )


if __name__ == "__main__":
    main()
