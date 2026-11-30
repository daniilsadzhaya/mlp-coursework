from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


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

split_index = int(len(X) * 0.8)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

print(f"Обучающая выборка: {len(X_train_scaled)} строк")
print(f"Тестовая выборка: {len(X_test_scaled)} строк")
