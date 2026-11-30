
import os
import pandas as pd

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)

HORIZONS = [30, 60, 90, 120]

def load_report(filename):
    path = os.path.join(REPORT_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing report: {path}")

    df = pd.read_csv(path)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace("-", "_")
        .str.replace(" ", "_")
    )

    return df


def get_column(df, possible_names):
    for name in possible_names:
        if name in df.columns:
            return name
    return None


def get_horizon(row):
    value = str(row).lower().replace("min", "").replace("minutes", "")
    digits = "".join(ch for ch in value if ch.isdigit())

    return int(digits) if digits else None


results = []


def add_result(task, horizon, metrics, target, status):
    results.append({
        "task": task,
        "horizon": horizon,
        **metrics,
        "prd_target": target,
        "prd_status": status
    })


# 1. VOLUME
volume = load_report("volume_horizon_comparison.csv")

h_col = get_column(volume, ["horizon"])
mae_col = get_column(volume, ["mae"])
rmse_col = get_column(volume, ["rmse"])
mape_col = get_column(volume, ["mape"])

for _, row in volume.iterrows():
    h = get_horizon(row[h_col])
    if h not in HORIZONS:
        continue

    mape = float(row[mape_col])
    if mape > 1:
        mape_percent = mape
    else:
        mape_percent = mape * 100

    add_result(
        "Traffic Volume",
        f"{h} min",
        {
            "MAE": round(float(row[mae_col]), 4),
            "RMSE": round(float(row[rmse_col]), 4),
            "MAPE_percent": round(mape_percent, 4)
        },
        "MAPE <= 12%",
        "MET" if mape_percent <= 12 else "NOT MET"
    )


# 2. SPEED
speed = load_report("speed_horizon_comparison.csv")

h_col = get_column(speed, ["horizon"])
mae_col = get_column(speed, ["mae"])
rmse_col = get_column(speed, ["rmse"])
mape_col = get_column(speed, ["mape"])

for _, row in speed.iterrows():
    h = get_horizon(row[h_col])
    if h not in HORIZONS:
        continue

    mape = float(row[mape_col])
    mape_percent = mape if mape > 1 else mape * 100

    add_result(
        "Average Speed",
        f"{h} min",
        {
            "MAE": round(float(row[mae_col]), 4),
            "RMSE": round(float(row[rmse_col]), 4),
            "MAPE_percent": round(mape_percent, 4)
        },
        "No numeric PRD threshold specified",
        "REVIEW"
    )


# 3. TRAVEL TIME
travel = load_report("travel_time_horizon_comparison.csv")

h_col = get_column(travel, ["horizon"])
mae_col = get_column(travel, ["mae"])
rmse_col = get_column(travel, ["rmse"])

for _, row in travel.iterrows():
    h = get_horizon(row[h_col])
    if h not in HORIZONS:
        continue

    add_result(
        "Travel Time",
        f"{h} min",
        {
            "MAE": round(float(row[mae_col]), 4),
            "RMSE": round(float(row[rmse_col]), 4)
        },
        "No numeric PRD threshold specified",
        "REVIEW"
    )


# 4. CONGESTION
congestion = load_report("congestion_horizon_comparison.csv")

h_col = get_column(congestion, ["horizon"])
accuracy_col = get_column(congestion, ["accuracy"])
f1_col = get_column(congestion, ["macro_f1", "macro_f1_score"])

for _, row in congestion.iterrows():
    h = get_horizon(row[h_col])
    if h not in HORIZONS:
        continue

    f1 = float(row[f1_col])

    add_result(
        "Congestion Classification",
        f"{h} min",
        {
            "Accuracy": round(float(row[accuracy_col]), 4),
            "Macro_F1": round(f1, 4)
        },
        "Macro-F1 >= 0.80",
        "MET" if f1 >= 0.80 else "NOT MET"
    )


# 5. ACCIDENT RISK
accident = load_report("accident_corrected_model_comparison.csv")

h_col = get_column(accident, ["horizon"])
roc_col = get_column(accident, ["roc_auc", "roc-auc"])
pr_col = get_column(accident, ["pr_auc", "pr-auc"])
precision_col = get_column(accident, ["precision"])
recall_col = get_column(accident, ["recall"])
f1_col = get_column(accident, ["f1"])

for _, row in accident.iterrows():
    h = get_horizon(row[h_col])
    if h not in HORIZONS:
        continue

    roc = float(row[roc_col])

    add_result(
        "Accident Risk",
        f"{h} min",
        {
            "ROC_AUC": round(roc, 4),
            "PR_AUC": round(float(row[pr_col]), 4),
            "Precision": round(float(row[precision_col]), 4),
            "Recall": round(float(row[recall_col]), 4),
            "F1": round(float(row[f1_col]), 4)
        },
        "ROC-AUC >= 0.75",
        "MET" if roc >= 0.75 else "NOT MET"
    )


# 6. LSTM VS BEST CLASSICAL VOLUME MODEL
lstm_rmse = 66.248
classical_rmse = 63.0445

add_result(
    "LSTM vs Classical Volume",
    "Overall",
    {
        "LSTM_RMSE": lstm_rmse,
        "Classical_XGBoost_RMSE": classical_rmse
    },
    "LSTM RMSE must be lower",
    "MET" if lstm_rmse < classical_rmse else "NOT MET"
)


# CREATE FINAL REPORT
final = pd.DataFrame(results)

column_order = [
    "task", "horizon", "MAE", "RMSE", "MAPE_percent",
    "Accuracy", "Macro_F1", "ROC_AUC", "PR_AUC",
    "Precision", "Recall", "F1",
    "LSTM_RMSE", "Classical_XGBoost_RMSE",
    "prd_target", "prd_status"
]

final = final.reindex(columns=column_order)

output_path = os.path.join(
    REPORT_DIR,
    "final_model_evaluation.csv"
)

final.to_csv(output_path, index=False)

print("\n========== FLOWCAST FINAL MODEL EVALUATION ==========\n")
print(final.to_string(index=False))

print("\n========== PRD TARGET SUMMARY ==========\n")

target_rows = final[
    final["prd_status"].isin(["MET", "NOT MET"])
]

print(target_rows[
    ["task", "horizon", "prd_target", "prd_status"]
].to_string(index=False))

print("\n========== OVERALL COUNTS ==========")
print("Targets met:", (target_rows["prd_status"] == "MET").sum())
print("Targets not met:", (target_rows["prd_status"] == "NOT MET").sum())

print("\nSaved:", output_path)