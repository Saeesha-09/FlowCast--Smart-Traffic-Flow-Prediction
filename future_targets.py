import pandas as pd

df = pd.read_csv("data/processed/flowcast_features.csv")
df["datetime"] = pd.to_datetime(df["datetime"])

future = df[["road_id", "datetime", "traffic_volume",
     "congestion_level", "travel_time"]].copy()

future["datetime"] -= pd.Timedelta(minutes = 30)

future.columns = ["road_id", "datetime", "next_traffic_volume",
     "next_congestion_level", "next_travel_time"]

df = df.merge(future, on = ["road_id", "datetime"], how = "left")

df.to_csv("data/processed/flowcast_features.csv", index = False)

print("Dataset shape: ", df.shape)