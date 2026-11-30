
import pandas as pd
from pathlib import Path

raw_path = Path("data/raw/weather_observations.csv")
processed_path = Path("data/processed/weather_cleaned.csv")

df = pd.read_csv(raw_path)

print("Original shape:", df.shape)

df["date"] = pd.to_datetime(
    df["date"], format="%d/%m/%Y"
)

df["weather_condition"] = (
    df["weather_condition"].str.strip() .str.lower()
)

weather_mapping = {
    "clear": "Clear", "cloudy": "Cloudy", "overcast": "Cloudy", 
    "rain": "Rain", "rainy": "Rain", "fog": "Fog", "foggy": "Fog"
}

df["weather_condition"] = (
    df["weather_condition"].map(weather_mapping)
)

df["temperature"] = df["temperature"].fillna(
    df.groupby("weather_condition")["temperature"].transform("median")
)

df["visibility"] = df["visibility"].fillna(
    df.groupby("weather_condition")["visibility"].transform("median")
)

print("\nMissing values after cleaning:", df.isnull().sum())

print(
    "\nDuplicate station-hour records:",
    df.duplicated(subset=["station_id", "date", "time"]).sum())

print("\nWeather conditions:")
print(df["weather_condition"].value_counts())

processed_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(processed_path, index=False)

print("\nWeather cleaning completed!")
print("Final shape:", df.shape)
print("Saved to:", processed_path)
