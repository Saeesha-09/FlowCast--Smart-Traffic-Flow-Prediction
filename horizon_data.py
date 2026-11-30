import os
import pandas as pd

DATA_DIR = "data/processed"

# Dataset filenames and their corresponding target columns
datasets = {
    "30min": {
        "next_traffic_volume.csv": "next_traffic_volume",
        "next_congestion_level.csv": "next_congestion_level",
        "next_travel_time.csv": "next_travel_time",
        "accident_risk.csv": "accident_risk"
    },
    "60min": {
        "traffic_volume_60min.csv": "traffic_volume_60min_target",
        "congestion_level_60min.csv": "congestion_level_60min_target",
        "travel_time_60min.csv": "travel_time_60min_target",
        "accident_risk_60min.csv": "accident_risk_60min_target"
    },
    "90min": {
        "traffic_volume_90min.csv": "traffic_volume_90min_target",
        "congestion_level_90min.csv": "congestion_level_90min_target",
        "travel_time_90min.csv": "travel_time_90min_target",
        "accident_risk_90min.csv": "accident_risk_90min_target"
    },
    "120min": {
        "traffic_volume_120min.csv": "traffic_volume_120min_target",
        "congestion_level_120min.csv": "congestion_level_120min_target",
        "travel_time_120min.csv": "travel_time_120min_target",
        "accident_risk_120min.csv": "accident_risk_120min_target"
    }
}

print("FLOWCAST - MULTI-HORIZON DATA VALIDATION")

all_passed = True

for horizon, files in datasets.items():
    print(f"\n--- {horizon.upper()} ---")

    for filename, target in files.items():
        path = os.path.join(DATA_DIR, filename)

        if not os.path.exists(path):
            print(f"MISSING FILE: {filename}")
            all_passed = False
            continue

        df = pd.read_csv(path)

        if target not in df.columns:
            print(f"TARGET COLUMN MISSING: {filename} -> {target}")
            all_passed = False
            continue

        missing = df[target].isna().sum()

        print(f"\n{filename}")
        print(f"Rows: {len(df):,}")
        print(f"Columns: {len(df.columns)}")
        print(f"Missing targets: {missing:,}")

        if missing > 0 or len(df) == 0:
            print("STATUS: CHECK REQUIRED")
            all_passed = False
        else:
            print("STATUS: PASSED")

        if "congestion" in filename:
            print("Target distribution:")
            print(df[target].value_counts().to_string())

        if "accident_risk" in filename:
            print("Accident risk distribution:")
            print(df[target].value_counts().to_string())

if all_passed:
    print("ALL DATASETS PASSED VALIDATION")
else:
    print("SOME DATASETS NEED ATTENTION")


