import pandas as pd

df = pd.read_csv("data/raw/traffic_sensor_log.csv")

df = df.drop_duplicates(subset = ["road_id", "date", "time"])

df.loc[df["traffic_volume"] < 0, "traffic_volume"] = None
df.loc[df["avg_speed"] > 200, "avg_speed"] = None
df.loc[df["occupancy"] > 100, "occupancy"] = None

print("Missing Values: ", df.isnull().sum())

df.to_csv("data/processed/traffic_cleaned.csv", index = False)

print("\nFinal Shape: ", df.shape)