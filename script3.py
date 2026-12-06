from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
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

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32).reshape(-1, 1)


class SimpleNN(nn.Module):
    def __init__(self, input_size):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


torch.manual_seed(42)
model = SimpleNN(input_size=X_train_scaled.shape[1])

# 8. Настраиваем обучение
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 9. Цикл обучения
epochs = 200
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f'Эпоха {epoch + 1}/{epochs}, Ошибка (Loss): {loss.item():.4f}')
