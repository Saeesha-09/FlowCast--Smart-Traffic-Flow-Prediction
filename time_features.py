import pandas as pd

df = pd.read_csv("data/processed/flowcast_merged.csv")

df["datetime"] = pd.to_datetime(df["datetime"])

df["hour"] = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek
df["day_of_month"] = df["datetime"].dt.day
df["month"] = df["datetime"].dt.month

df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

df.to_csv("data/processed/flowcast_features.csv", index = False)

print("time features created successfully")

print("\nNew feature: ")
print(df[["datetime", "hour", "day_of_week", 
    "day_of_month", "month", "is_weekend"]].head())

print("\nFinal shape: " ,df.shape)
