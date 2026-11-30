from pathlib import Path

import pandas as pd


data_path = Path(__file__).with_name("big_data.csv")
df = pd.read_csv(data_path, parse_dates=["date"])
df = df.sort_values("date")

df["return"] = df["close"].pct_change()
df["volatility"] = df["return"].rolling(5).std()
df["target"] = df["close"].shift(-1)

features = ["close", "return", "volatility", "volume"]
df = df.dropna(subset=features + ["target"])
X = df[features].to_numpy()
y = df["target"].to_numpy()

print(df[["date", *features, "target"]].head().to_string(index=False))
print(f"Подготовлено строк: {len(X)}")
