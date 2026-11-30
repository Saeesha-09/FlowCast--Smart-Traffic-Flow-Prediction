import glob
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ================= FLOWCAST | NORTHLINE TRAFFIC DESK =================
st.set_page_config(page_title="FlowCast | Northline Traffic Desk", layout="wide")

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "processed"
MODELS = BASE / "models"
REPORTS = BASE / "reports"

BG = "#0B1522"
PANEL = "#152335"
TEAL = "#43C6AC"
BLUE = "#68A7F0"
AMBER = "#F4B544"
CORAL = "#F27D72"
PURPLE = "#B49AF7"
GREEN = "#8DD35F"
PALETTE = [TEAL, BLUE, AMBER, CORAL, PURPLE, GREEN]

CONGESTION_ORDER = ["Free-flow", "Moderate", "Heavy", "Severe"]
CONGESTION_COLORS = {
    "Free-flow": TEAL,
    "Moderate": BLUE,
    "Heavy": AMBER,
    "Severe": CORAL,
}
CONGESTION_ALIASES = {
    "free-flow": "Free-flow",
    "free flow": "Free-flow",
    "free_flow": "Free-flow",
    "freeflow": "Free-flow",
    "low": "Free-flow",
    "moderate": "Moderate",
    "medium": "Moderate",
    "heavy": "Heavy",
    "high": "Heavy",
    "severe": "Severe",
    "very heavy": "Severe",
    "very_heavy": "Severe",
}

st.markdown(
    f"""
    <style>
    .stApp {{background:{BG}; color:#E8EDF4;}}
    [data-testid="stHeader"] {{background:{BG};}}
    [data-testid="stSidebar"] {{background:{PANEL};}}
    .block-container {{padding-top:1.4rem; padding-bottom:3rem; max-width:1550px;}}
    h1,h2,h3 {{color:#E8EDF4;}}
    div[data-testid="stMetric"] {{
        background:{PANEL}; border:1px solid #263A50;
        padding:13px; border-radius:10px;
    }}
    [data-testid="stMetricLabel"] {{color:#AFC1D3;}}
    .stButton>button {{border-radius:8px; font-weight:650;}}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading FlowCast traffic data...")
def load_data():
    path = DATA / "flowcast_features.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, low_memory=False)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    elif "date" in df.columns and "time" in df.columns:
        df["datetime"] = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str),
            errors="coerce",
        )
    return df


@st.cache_data(show_spinner=False)
def load_report(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_artifact(path):
    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def cached_model(task, horizon):
    candidates = {
        "volume": [f"volume_xgboost_{horizon}min.joblib"],
        "speed": [f"speed_xgboost_{horizon}min.joblib"],
        "congestion": [
            f"congestion_random_forest_{horizon}min.joblib",
            f"congestion_svm_{horizon}min.joblib",
        ],
        "accident": [f"accident_xgboost_corrected_{horizon}min.joblib"],
        "travel": [f"travel_time_random_forest_{horizon}min.joblib"],
    }
    for filename in candidates.get(task, []):
        path = MODELS / filename
        if path.exists():
            return load_artifact(str(path))
    return None


def report(filename):
    path = REPORTS / filename
    return load_report(str(path)) if path.exists() else None


def heading(title, note=None):
    st.markdown("---")
    st.subheader(title)
    if note:
        st.caption(note)


def find_col(df, choices):
    if df is None:
        return None
    lookup = {str(col).lower(): col for col in df.columns}
    for choice in choices:
        if choice.lower() in lookup:
            return lookup[choice.lower()]
    return None


def fmt(value, digits=1):
    try:
        return "—" if pd.isna(value) else f"{float(value):,.{digits}f}"
    except Exception:
        return "—"


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def unpack_artifact(artifact):
    if artifact is None:
        return None, [], {}, None
    if isinstance(artifact, dict):
        return (
            artifact.get("model"),
            list(artifact.get("features", [])),
            artifact.get("medians", {}),
            artifact.get("encoder"),
        )

    feature_names = getattr(artifact, "feature_names_in_", None)
    if feature_names is None and hasattr(artifact, "get_booster"):
        try:
            feature_names = artifact.get_booster().feature_names
        except Exception:
            feature_names = None
    return artifact, list(feature_names) if feature_names is not None else [], {}, None


def make_model_input(artifact, row):
    model_obj, feature_names, medians, _ = unpack_artifact(artifact)
    if model_obj is None or not feature_names:
        return None

    input_frame = pd.DataFrame([row])
    for feature in feature_names:
        if feature not in input_frame.columns:
            input_frame[feature] = np.nan

    input_frame = input_frame[feature_names].copy()

    for feature in feature_names:
        input_frame[feature] = pd.to_numeric(input_frame[feature], errors="coerce")
        fill_value = medians.get(feature, 0) if hasattr(medians, "get") else 0
        input_frame[feature] = input_frame[feature].fillna(fill_value)

    return input_frame


def predict_regression(artifact, row):
    model_obj, _, _, _ = unpack_artifact(artifact)
    model_input = make_model_input(artifact, row)

    if model_obj is None or model_input is None:
        return None

    try:
        value = float(np.asarray(model_obj.predict(model_input)).reshape(-1)[0])
        return value if np.isfinite(value) else None

    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


def predict_accident_probability(artifact, row):
    model_obj, _, _, _ = unpack_artifact(artifact)
    model_input = make_model_input(artifact, row)
    if model_obj is None or model_input is None or not hasattr(model_obj, "predict_proba"):
        return None
    try:
        probabilities = model_obj.predict_proba(model_input)[0]
        classes = list(getattr(model_obj, "classes_", []))
        positive_index = classes.index(1) if 1 in classes else len(probabilities) - 1
        probability = float(probabilities[positive_index])
        return probability if np.isfinite(probability) else None
    except Exception:
        return None


def normalize_congestion(value):
    if value is None or pd.isna(value):
        return None
    return CONGESTION_ALIASES.get(str(value).strip().lower())


def severity_number(label):
    return {
        "Free-flow": 0,
        "Moderate": 1,
        "Heavy": 2,
        "Severe": 3,
    }.get(label)


def calibrated_congestion_fallback(
    row,
    predicted_volume,
    volume_col,
    speed_col,
    capacity_col,
    congestion_col,
    source_df,
):
    """
    Empirical fallback:
    1) Prefer predicted volume / road capacity, calibrated against the
       dataset's existing congestion labels.
    2) If capacity is unavailable, use predicted speed calibrated against
       the observed speed distribution for each congestion label.
    No arbitrary universal cut-offs are hardcoded.
    """
    if congestion_col is None or congestion_col not in source_df.columns:
        return None, None

    labels = source_df[congestion_col].map(normalize_congestion)
    valid = labels.notna()
    if valid.sum() == 0:
        return None, None

    # Preferred metric: volume-to-capacity ratio, if both inputs exist.
    if (
        predicted_volume is not None
        and capacity_col is not None
        and capacity_col in row
    ):
        capacity = pd.to_numeric(row.get(capacity_col), errors="coerce")
        if pd.notna(capacity) and capacity > 0:
            observed_capacity = numeric(source_df[capacity_col])
            observed_volume = numeric(source_df[volume_col]) if volume_col else None
            if observed_volume is not None:
                ratio = observed_volume / observed_capacity.replace(0, np.nan)
                calibration = pd.DataFrame({"ratio": ratio, "label": labels}).dropna()
                medians = calibration.groupby("label")["ratio"].median()
                predicted_ratio = float(predicted_volume) / float(capacity)
                if len(medians) >= 2 and np.isfinite(predicted_ratio):
                    selected = min(
                        medians.index,
                        key=lambda label: abs(float(medians[label]) - predicted_ratio),
                    )
                    return selected, "fallback: predicted volume-to-capacity ratio calibrated against historical congestion labels"

    # Secondary metric: predicted speed, calibrated against historical labels.
    if speed_col and speed_col in source_df.columns:
        observed_speed = numeric(source_df[speed_col])
        calibration = pd.DataFrame(
            {"speed": observed_speed, "label": labels}
        ).dropna()
        medians = calibration.groupby("label")["speed"].median()
        predicted_speed = row.get("__predicted_speed")
        if predicted_speed is not None and len(medians) >= 2:
            predicted_speed = float(predicted_speed)
            selected = min(
                medians.index,
                key=lambda label: abs(float(medians[label]) - predicted_speed),
            )
            return selected, "fallback: predicted speed calibrated against historical congestion labels"

    return None, None


def decode_congestion_prediction(artifact, raw_prediction):
    if raw_prediction is None:
        return None
    _, _, _, encoder = unpack_artifact(artifact)

    if encoder is not None:
        try:
            decoded = encoder.inverse_transform([int(round(float(raw_prediction)))])[0]
            return normalize_congestion(decoded) or str(decoded)
        except Exception:
            pass

    normalized = normalize_congestion(raw_prediction)
    if normalized:
        return normalized

    # Handle integer class predictions only when model class order is known.
    model_obj, _, _, _ = unpack_artifact(artifact)
    classes = getattr(model_obj, "classes_", None)
    if classes is not None:
        try:
            class_index = int(round(float(raw_prediction)))
            if class_index in range(len(classes)):
                decoded = normalize_congestion(classes[class_index])
                if decoded:
                    return decoded
        except Exception:
            pass
    return None


def plot_style(ax, fig):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="#D6E1EC")
    ax.grid(alpha=0.18)
    for spine in ax.spines.values():
        spine.set_color("#33465A")


# ================= DATA PREPARATION =================
traffic = load_data()
if traffic is None:
    st.error("FlowCast processed traffic data could not be found. Check the project data folder.")
    st.stop()

TIME = find_col(traffic, ["datetime"])
ROAD = find_col(traffic, ["road_id", "segment_id", "road_segment"])
VOL = find_col(traffic, ["traffic_volume", "vehicle_count", "avg_volume"])
SPEED = find_col(traffic, ["avg_speed", "average_speed", "speed"])
CONG = find_col(traffic, ["congestion_level", "congestion"])
TRAVEL = find_col(traffic, ["travel_time", "next_travel_time"])
WEATHER = find_col(traffic, ["weather_condition"])
CAPACITY = find_col(traffic, ["road_capacity", "capacity"])

if TIME is None:
    st.error("The traffic dataset does not contain a usable datetime column.")
    st.stop()

traffic[TIME] = pd.to_datetime(traffic[TIME], errors="coerce")
traffic = traffic.dropna(subset=[TIME]).sort_values(TIME).copy()
roads = sorted(traffic[ROAD].astype(str).dropna().unique()) if ROAD else []

st.title("FlowCast")
st.caption("Northline Traffic Desk | Smart Traffic Flow Prediction System")

# ================= 1. OVERVIEW =================
heading("Overview")
overview = st.columns(4)
overview[0].metric("Road segments", traffic[ROAD].nunique() if ROAD else "—")
overview[1].metric("Traffic records", f"{len(traffic):,}")
overview[2].metric("Average traffic", fmt(numeric(traffic[VOL]).mean(), 0) if VOL else "—")
overview[3].metric("Average speed", fmt(numeric(traffic[SPEED]).mean()) if SPEED else "—")

# ================= 2. NEXT-HORIZON PREDICTION =================

heading(
    "Next-Horizon Prediction",
    "Select a road, observation timestamp and forecast horizon. Predictions run only when Predict is pressed.",
)

selected_road = roads[0] if roads else None
selected_time = traffic[TIME].max()
horizon = 30

if ROAD and roads:
    valid_times = traffic[TIME].dropna().sort_values().drop_duplicates().tolist()
    road_col, time_col, horizon_col = st.columns([1.2, 1.6, 1.0])

    with road_col:
        selected_road = st.selectbox("Road segment", roads, key="forecast_road")

    with time_col:
        selected_time = st.selectbox(
            "Observation timestamp",
            valid_times,
            index=len(valid_times) - 1,
            format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y | %H:%M"),
            key="forecast_time",
        )

    with horizon_col:
        horizon = st.selectbox(
            "Forecast horizon (minutes)",
            [30, 60, 90, 120],
            key="forecast_horizon",
        )

    predict_clicked = st.button("Predict", type="primary", use_container_width=True)

    if predict_clicked:
        selected_rows = traffic[
            (traffic[ROAD].astype(str) == str(selected_road))
            & (traffic[TIME] == pd.Timestamp(selected_time))
        ]

        if selected_rows.empty:
            st.warning("No matching observation was found for the selected road and timestamp.")
        else:
            selected_row = selected_rows.iloc[0].to_dict()

            artifacts = {
                task: cached_model(task, str(horizon))
                for task in ["volume", "speed", "travel", "accident"]
            }

            predicted_volume = predict_regression(artifacts["volume"], selected_row)
            predicted_speed = predict_regression(artifacts["speed"], selected_row)
            predicted_travel = predict_regression(artifacts["travel"], selected_row)
            accident_probability = predict_accident_probability(
                artifacts["accident"], selected_row
            )

            prediction_cols = st.columns(4)

            prediction_cols[0].metric(
                "Predicted volume",
                fmt(predicted_volume, 0) if predicted_volume is not None else "Unavailable",
            )
            prediction_cols[1].metric(
                "Predicted speed",
                f"{fmt(predicted_speed)} km/h" if predicted_speed is not None else "Unavailable",
            )
            prediction_cols[2].metric(
                "Predicted travel time",
                f"{fmt(predicted_travel)} min" if predicted_travel is not None else "Unavailable",
            )
            prediction_cols[3].metric(
                "Accident risk",
                f"{fmt(accident_probability * 100)}%" if accident_probability is not None else "Unavailable",
            )

            st.caption(
                f"Forecast horizon: {horizon} minutes. Results are generated for "
                f"{selected_road} using the selected observation timestamp."
            )

            st.warning(
                "Accident-risk predictions are experimental and have weak evaluation performance. "
                "Do not use them as a safety warning or as a substitute for real-time traffic information."
            )

            missing_models = [
                task for task, artifact in artifacts.items() if artifact is None
            ]
            if missing_models:
                st.caption(
                    "Saved model unavailable for: "
                    + ", ".join(missing_models)
                    + ". Other available predictions are still displayed."
                )
else:
    st.info("Road or timestamp information is unavailable in the processed dataset.")

# ================= 3. HISTORICAL TRAFFIC ANALYSIS =================
heading(
    "Historical Traffic Analysis",
    "Hourly traffic volume and speed trends for the selected road. Each series is normalized independently to compare its pattern.",
)

if ROAD and VOL and SPEED and selected_road is not None:
    historical = traffic[traffic[ROAD].astype(str) == str(selected_road)].copy()
    historical = historical.set_index(TIME)
    hourly = (
        historical[[VOL, SPEED]]
        .apply(numeric)
        .resample("1h")
        .mean()
        .dropna(how="all")
        .tail(168)
    )

    if not hourly.empty:
        normalized = hourly.copy()
        for column in normalized.columns:
            minimum = normalized[column].min()
            maximum = normalized[column].max()
            if pd.notna(minimum) and pd.notna(maximum) and maximum > minimum:
                normalized[column] = (normalized[column] - minimum) / (maximum - minimum)
            else:
                normalized[column] = 0.0

        fig, ax = plt.subplots(figsize=(13, 4.4))
        plot_style(ax, fig)
        for index, column in enumerate(normalized.columns):
            ax.plot(
                normalized.index,
                normalized[column],
                label=str(column),
                color=PALETTE[index],
                linewidth=2,
            )
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Normalized trend (0–1)", color="#D6E1EC")
        ax.set_xlabel("Time", color="#D6E1EC")
        ax.legend(
            loc="upper left",
            facecolor=PANEL,
            edgecolor="#33465A",
            labelcolor="#E8EDF4",
        )
        fig.autofmt_xdate()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(
            "The lines show relative changes over time, not comparable raw units. "
            "Dataset-wide averages are shown in the Overview."
        )
    else:
        st.info("There are not enough observations to display historical trends for this road.")
else:
    st.info("Historical analysis requires road, traffic-volume and speed columns.")

# ================= 4. CONGESTION ANALYSIS =================
heading(
    "Congestion Analysis",
    "Overall distribution of recorded congestion categories across the available road segments and observation periods.",
)

if CONG:
    congestion_labels = traffic[CONG].map(normalize_congestion).dropna()
    distribution = (
        congestion_labels.value_counts()
        .reindex(CONGESTION_ORDER, fill_value=0)
    )
    distribution = distribution[distribution > 0]

    if not distribution.empty:
        chart_col, explanation_col = st.columns([1.15, 1])

        with chart_col:
            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            fig.patch.set_facecolor(BG)
            ax.set_facecolor(BG)
            ax.pie(
                distribution.values,
                labels=distribution.index,
                colors=[CONGESTION_COLORS[label] for label in distribution.index],
                autopct=lambda pct: f"{pct:.1f}%" if pct >= 3 else "",
                startangle=90,
                pctdistance=0.72,
                textprops={"color": "#E8EDF4", "fontsize": 9},
                wedgeprops={"edgecolor": BG, "linewidth": 2},
            )
            ax.set_title(
                "Recorded Congestion Distribution",
                color="#E8EDF4",
                fontsize=12,
                pad=12,
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with explanation_col:
            st.markdown("**How this chart is calculated**")
            st.write(
                "Each valid row in the processed traffic dataset represents one recorded "
                "observation. The chart counts the observations assigned to each congestion "
                "category and converts those counts into percentages of all valid congestion records."
            )
            total_records = int(distribution.sum())
            st.metric("Valid congestion observations", f"{total_records:,}")

            overview_rows = []
            for label in CONGESTION_ORDER:
                count = int(distribution.get(label, 0))
                percentage = count / total_records * 100 if total_records else 0
                overview_rows.append(
                    {
                        "Congestion category": label,
                        "Records": f"{count:,}",
                        "Share": f"{percentage:.1f}%",
                    }
                )
            st.dataframe(
                pd.DataFrame(overview_rows),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "This is a historical dataset summary, not a live forecast or a road-by-road ranking."
            )
    else:
        st.info(
            "No recognized congestion labels were found. Expected categories are "
            "Free-flow, Moderate, Heavy and Severe."
        )
else:
    st.info("The processed dataset does not contain a congestion-level column.")

# ================= 5. MODEL INTELLIGENCE =================
heading(
    "Model Intelligence",
    "Evaluation reports and metric comparisons for the trained models.",
)

report_files = {
    "Volume": "volume_horizon_comparison.csv",
    "Speed": "speed_horizon_comparison.csv",
    "Travel time": "travel_time_horizon_comparison.csv",
    "Congestion": "congestion_horizon_comparison.csv",
    "Accident risk": "accident_corrected_model_comparison.csv",
    "SVM baseline": "svm_baseline_comparison.csv",
}

for label, filename in report_files.items():
    with st.expander(label, expanded=(label == "Volume")):
        evaluation = report(filename)
        if evaluation is None:
            st.info(f"{label} evaluation report is not available.")
            continue

        display_evaluation = evaluation.drop(
            columns=[
                col for col in evaluation.columns
                if "model_path" in col.lower() or "model-path" in col.lower()
            ],
            errors="ignore",
        )

        st.dataframe(display_evaluation, hide_index=True, use_container_width=True)
        
        metric_columns = [
            column
            for column in evaluation.columns
            if pd.api.types.is_numeric_dtype(evaluation[column])
            and any(
                key in column.lower()
                for key in [
                    "accuracy",
                    "f1",
                    "auc",
                    "mae",
                    "rmse",
                    "mape",
                    "precision",
                    "recall",
                ]
            )
        ]
        horizon_column = next(
            (
                column
                for column in evaluation.columns
                if any(key in column.lower() for key in ["horizon", "minutes"])
            ),
            None,
        )

        for start in range(0, len(metric_columns), 3):
            metric_pair = metric_columns[start : start + 3]
            chart_columns = st.columns(3)
            for chart_container, metric in zip(chart_columns, metric_pair):
                with chart_container:
                    st.markdown(f"**{metric.replace('_', ' ').title()}**")
                    chart_data = (
                        evaluation.set_index(horizon_column)[[metric]]
                        if horizon_column
                        else evaluation[[metric]]
                    )
                    st.bar_chart(chart_data, use_container_width=True)

with st.expander("Feature importance", expanded=False):
    volume_artifact = cached_model("volume", "30")
    volume_model, volume_features, _, _ = unpack_artifact(volume_artifact)
    if (
        volume_model is not None
        and hasattr(volume_model, "feature_importances_")
        and len(volume_features) == len(volume_model.feature_importances_)
    ):
        importance = (
            pd.DataFrame(
                {
                    "Feature": volume_features,
                    "Importance": volume_model.feature_importances_,
                }
            )
            .sort_values("Importance", ascending=False)
            .head(15)
        )
        st.bar_chart(importance.set_index("Feature"), use_container_width=True)
    else:
        st.info("Feature importance is not available for the saved 30-minute volume model.")

# ================= 6. ROAD COMPARISON & RANKING =================
heading(
    "Road Comparison & Ranking",
    "Descriptive ranking based on observed speed, travel time, congestion burden and speed consistency. It is not a navigation recommendation.",
)

if ROAD and SPEED and VOL:
    comparison = traffic.copy()
    comparison[SPEED] = numeric(comparison[SPEED])
    comparison[VOL] = numeric(comparison[VOL])
    comparison["travel_numeric"] = numeric(comparison[TRAVEL]) if TRAVEL else np.nan

    if CONG:
        comparison["heavy_share"] = (
            comparison[CONG]
            .map(normalize_congestion)
            .isin(["Heavy", "Severe"])
            .astype(float)
        )
        comparison.loc[comparison[CONG].isna(), "heavy_share"] = np.nan
    else:
        comparison["heavy_share"] = np.nan

    summary = (
        comparison.groupby(ROAD)
        .agg(
            avg_speed=(SPEED, "mean"),
            avg_volume=(VOL, "mean"),
            avg_travel=("travel_numeric", "mean"),
            heavy_share=("heavy_share", "mean"),
            speed_std=(SPEED, "std"),
        )
        .reset_index()
    )
    summary["speed_std"] = summary["speed_std"].fillna(0)

    def normalized_score(series, higher_is_better=True):
        values = series.astype(float)
        minimum = values.min()
        maximum = values.max()
        if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum == minimum:
            return pd.Series(50.0, index=values.index)
        score = (values - minimum) / (maximum - minimum) * 100
        return score if higher_is_better else 100 - score

    summary["speed_score"] = normalized_score(summary["avg_speed"], True)
    summary["time_score"] = normalized_score(summary["avg_travel"], False)
    summary["congestion_score"] = normalized_score(summary["heavy_share"], False)
    summary["stability_score"] = normalized_score(summary["speed_std"], False)

    weights = {
        "speed_score": 0.35,
        "time_score": 0.30,
        "congestion_score": 0.25,
        "stability_score": 0.10,
    }
    available_factors = [
        factor for factor in weights if summary[factor].notna().any()
    ]
    weight_total = sum(weights[factor] for factor in available_factors)

    if weight_total:
        summary["score"] = sum(
            summary[factor].fillna(50) * (weights[factor] / weight_total)
            for factor in available_factors
        )
    else:
        summary["score"] = 50.0

    summary = summary.sort_values("score", ascending=False).reset_index(drop=True)
    summary.insert(0, "Rank", np.arange(1, len(summary) + 1))

    if not summary.empty:
        best = summary.iloc[0]
        worst = summary.iloc[-1]
        road_metrics = st.columns(4)
        road_metrics[0].metric("Top-ranked road", str(best[ROAD]))
        road_metrics[1].metric("Performance score", f"{best['score']:.1f}/100")
        road_metrics[2].metric("Lowest-ranked road", str(worst[ROAD]))
        road_metrics[3].metric("Roads compared", str(len(summary)))

        display = summary[
            [
                "Rank",
                ROAD,
                "score",
                "avg_speed",
                "avg_travel",
                "heavy_share",
                "avg_volume",
            ]
        ].copy()
        display.columns = [
            "Rank",
            "Road segment",
            "Score / 100",
            "Average speed",
            "Average travel time",
            "Heavy / severe share (%)",
            "Average volume",
        ]
        display["Score / 100"] = display["Score / 100"].round(1)
        display["Average speed"] = display["Average speed"].round(2)
        display["Average travel time"] = display["Average travel time"].round(2)
        display["Heavy / severe share (%)"] = (
            display["Heavy / severe share (%)"] * 100
        ).round(1)
        display["Average volume"] = display["Average volume"].round(0)

        st.dataframe(display, hide_index=True, use_container_width=True)
        st.caption(
            "When all factors are available, weights are: average speed 35%, "
            "average travel time 30%, heavy/severe congestion share 25%, and "
            "speed consistency 10%. Missing values are neutralized and weights "
            "are rescaled. This ranking summarizes historical records."
        )
else:
    st.info("Road comparison requires road, speed and traffic-volume data.")

# ================= 7. WEATHER VS TRAFFIC =================
heading(
    "Weather vs Traffic",
    "Descriptive comparisons of observed traffic under different weather conditions. These patterns do not establish causation.",
)

if WEATHER and VOL:
    weather_data = traffic.copy()
    weather_data[VOL] = numeric(weather_data[VOL])
    if SPEED:
        weather_data[SPEED] = numeric(weather_data[SPEED])

    weather_data = weather_data.dropna(subset=[WEATHER, VOL])
    weather_volume = (
        weather_data.groupby(WEATHER)[VOL]
        .mean()
        .sort_values(ascending=False)
    )

    weather_col, rainfall_col = st.columns(2)
    with weather_col:
        st.markdown("**Average traffic volume by weather condition**")
        st.bar_chart(weather_volume, use_container_width=True)

    with rainfall_col:
        if "rainfall" in weather_data.columns and SPEED:
            rainfall = numeric(weather_data["rainfall"]).clip(lower=0)
            rainfall_groups = pd.cut(
                rainfall,
                bins=[-0.001, 0, 1, 5, 20, np.inf],
                labels=["No rain", "Light", "Moderate", "Heavy", "Very heavy"],
                include_lowest=True,
            )
            speed_by_rainfall = (
                weather_data.assign(rainfall_group=rainfall_groups)
                .groupby("rainfall_group", observed=False)[SPEED]
                .mean()
                .dropna()
            )
            st.markdown("**Average speed by rainfall group**")
            st.bar_chart(speed_by_rainfall, use_container_width=True)
        else:
            st.info("Rainfall data or average-speed data is unavailable for this comparison.")

    st.dataframe(
        weather_volume.rename("Mean traffic volume").reset_index(),
        hide_index=True,
        use_container_width=True,
    )
else:
    st.info("Weather-condition or traffic-volume fields are unavailable.")