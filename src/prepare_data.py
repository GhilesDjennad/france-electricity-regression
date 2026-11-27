import pandas as pd
import matplotlib.pyplot as plt

consumption_df = pd.read_csv("data/raw/consumption.csv", sep=";")
temperature_df = pd.read_csv("data/raw/temperature.csv", sep=";")

consumption_df = consumption_df[["Date", "Consommation brute électricité (MW) - RTE"]]
temperature_df = temperature_df[["Date","TMoy (°C)"]]

consumption_df = consumption_df.rename(columns={"Date": "date","Consommation brute électricité (MW) - RTE": "consumption_mw"})
temperature_df = temperature_df.rename(columns={"Date": "date", "TMoy (°C)": "temperature"})

consumption_df["date"] = pd.to_datetime(consumption_df["date"], format="%d/%m/%Y")
temperature_df["date"] = pd.to_datetime(temperature_df["date"], format="%Y-%m-%d")

consumption_df = consumption_df.groupby("date", as_index=False).mean()
temperature_df = temperature_df.groupby("date", as_index=False).mean()

consumption_df = consumption_df.assign(consumption_gw = consumption_df["consumption_mw"] / 1000)
consumption_df = consumption_df.drop(columns=["consumption_mw"])

df = pd.merge(consumption_df, temperature_df, on="date")
df.to_csv("data/processed/daily.csv", index=False)

plt.scatter(df["temperature"], df["consumption_gw"], s=5, alpha=0.3)
plt.title("Daily electricity consumption vs temperature (France, 2018-2026)")
plt.xlabel("Average temperature (°C)")
plt.ylabel("Average consumption (GW)")
plt.grid(alpha=0.3)
plt.savefig("docs/images/raw_data.png", dpi=150, bbox_inches="tight")
plt.show()