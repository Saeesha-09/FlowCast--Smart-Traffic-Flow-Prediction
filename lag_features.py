
import pandas as pd

df = pd.read_csv("data/processed/flowcast_features.csv")

df["datetime"] = pd.to_datetime(df["datetime"])

df = df.sort_values(["road_id", "datetime"])

columns = ["traffic_volume", "avg_speed", "occupancy"]

for minutes, label in [(30, "30min"), (60, "1hour"), (1440, "24hours")]:

    previous = df[["road_id", "datetime"] + columns].copy()

    previous["datetime"] = (
        previous["datetime"] + pd.Timedelta(minutes=minutes)
    )

    previous = previous.rename(columns={
        "traffic_volume": f"traffic_volume_lag_{label}",
        "avg_speed": f"avg_speed_lag_{label}",
        "occupancy": f"occupancy_lag_{label}"
    })

    df = df.merge( previous, on=["road_id", "datetime"], how="left")

df.to_csv("data/processed/flowcast_features.csv", index=False)

print("Lag features created successfully!")

print("\nNew lag features:")
print(df.filter(like="_lag_").head())

print("\nFinal shape:", df.shape)