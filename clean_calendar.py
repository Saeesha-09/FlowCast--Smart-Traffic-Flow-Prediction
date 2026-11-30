import pandas as pd
from pathlib import Path

raw_path = Path("data/raw/calendar_events.csv")
processed_path = Path("data/processed/calendar_events.csv")

df = pd.read_csv(raw_path)

print("Original Shape: ", df.shape)

df["date"] = pd.to_datetime(df["date"])

print("Duplicate dates: ", df["date"].duplicated().sum())

print("\nMissing values: ", df.isnull().sum())

print("\nFlag values: ", df[["public_holiday", "event_flag", "roadwork_flag"]].nunique())

processed_path.parent.mkdir(parents = True, exist_ok = True)
df.to_csv(processed_path, index = False)

print("\nCalendar dataset saved successfully!")
print("Final shape: ", df.shape)