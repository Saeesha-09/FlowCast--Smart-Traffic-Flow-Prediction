
import pandas as pd

# Load cleaned datasets
traffic = pd.read_csv("data/processed/traffic_cleaned.csv")
weather = pd.read_csv("data/processed/weather_cleaned.csv")
calendar = pd.read_csv("data/processed/calendar_events.csv")

# Convert dates and times
traffic["datetime"] = pd.to_datetime(traffic["date"] + " " + traffic["time"])
weather["datetime"] = pd.to_datetime(weather["date"] + " " + weather["time"])

# Match traffic with hourly weather
traffic["weather_datetime"] = traffic["datetime"].dt.floor("h")

weather = weather.drop(columns=["date", "time"])

df = traffic.merge(
    weather,
    left_on=["weather_station_id", "weather_datetime"],
    right_on=["station_id", "datetime"],
    how="left"
)

# Remove extra weather matching columns
df = df.drop(columns=["station_id", "datetime_y"])
df = df.rename(columns={"datetime_x": "datetime"})

# Match traffic with calendar
calendar["date"] = pd.to_datetime(calendar["date"]).dt.date
df["calendar_date"] = pd.to_datetime(df["date"]).dt.date

df = df.merge(
    calendar,
    left_on="calendar_date",
    right_on="date",
    how="left",
    suffixes=("", "_calendar")
)

# Save merged dataset
df.to_csv("data/processed/flowcast_merged.csv", index=False)

print("Merged dataset shape:", df.shape)
print("\nMissing values after merging:")
print(df.isnull().sum())

print("\nMerged dataset saved successfully!")
