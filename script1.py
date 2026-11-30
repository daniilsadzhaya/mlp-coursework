import pandas as pd
import numpy as np

# Генерируем 500 дней случайных, но реалистичных котировок (как будто это акции)
np.random.seed(42)
days = 500
price = 100 # начальная цена
prices = []

for _ in range(days):
    # цена меняется на случайный процент от -2% до +2%
    price = price * (1 + np.random.normal(0, 0.01))
    prices.append(price)

# Создаем таблицу
df_real = pd.DataFrame({
    'date': pd.date_range(start='2022-01-01', periods=days),
    'open': prices,
    'high': [p * 1.01 for p in prices],
    'low': [p * 0.99 for p in prices],
    'close': prices,
    'volume': np.random.randint(10000, 50000, size=days)
})

# Сохраняем в файл
df_real.to_csv("big_data.csv", index=False)
print("Файл big_data.csv на 500 строк создан!")