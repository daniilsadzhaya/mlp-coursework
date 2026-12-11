from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


DEFAULT_DATA = Path(r"C:\Users\Daniil\futures\SBRF день\001 SBRF-12.17_FT")
PRICES = ["Open", "High", "Low", "Close"]
FEATURES = ["Close", "return", "volatility", "Volume"]


def load_sessions(path, *, legacy_symbol=None):
    path = Path(path)
    if not path.is_file():
        path = Path(str(path) + ".csv")
    df = pd.read_csv(path, sep=";", decimal=",").rename(columns={"Tiker": "Symbol"})
    dropped_placeholder = 0
    symbol_from_name = False
    if legacy_symbol is not None:
        if "Symbol" not in df:
            df["Symbol"] = legacy_symbol
            symbol_from_name = True
        # Служебная строка архива, которая не описывает торги.
        placeholder = df.Date.eq("01.01.1900") & df[["Open", "High", "Low", "Volume"]].eq(0).all(axis=1)
        dropped_placeholder = int(placeholder.sum())
        df = df.loc[~placeholder].copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d.%m.%Y")
    df = df.sort_values("Date").reset_index(drop=True)
    numeric = PRICES + ["Volume"]
    df[numeric] = df[numeric].apply(pd.to_numeric)
    if (df[["Date", "Symbol"]].isna().any().any() or df["Date"].duplicated().any()
            or df["Symbol"].nunique() != 1):
        raise ValueError("Нужен один контракт и одна строка на дату.")
    if (not np.isfinite(df[numeric]).all().all() or (df.Low <= 0).any()
            or (df.Volume < 0).any() or (df.High < df[["Open", "Close"]].max(axis=1)).any()
            or (df.Low > df[["Open", "Close"]].min(axis=1)).any()):
        raise ValueError("Обнаружена некорректная свеча.")
    df["return"] = df.Close.pct_change()
    df["volatility"] = df["return"].rolling(5).std()
    df.attrs.update(dropped_placeholder=dropped_placeholder, symbol_from_name=symbol_from_name)
    return df


def load_hourly(path):
    path = Path(path)
    if not path.is_file():
        path = Path(str(path) + ".csv")
    df = pd.read_csv(path, sep=";", decimal=",")
    df["Date"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d.%m.%Y %H:%M:%S"
    )
    df = df.sort_values("Date").reset_index(drop=True)
    numeric = PRICES + ["Volume"]
    df[numeric] = df[numeric].apply(pd.to_numeric)
    if (df[["Date", "Symbol"]].isna().any().any() or df["Date"].duplicated().any()
            or df["Symbol"].nunique() != 1):
        raise ValueError("Нужен один контракт и одна строка на время свечи.")
    if (not np.isfinite(df[numeric]).all().all() or (df.Low <= 0).any()
            or (df.Volume < 0).any() or (df.High < df[["Open", "Close"]].max(axis=1)).any()
            or (df.Low > df[["Open", "Close"]].min(axis=1)).any()):
        raise ValueError("Обнаружена некорректная свеча.")
    df["return"] = df.Close.pct_change()
    df["volatility"] = df["return"].rolling(5).std()
    return df


def prepare(df, horizon, intraday=False):
    # И день прогноза, и день ответа должны попасть в один период.
    n = len(df)
    if not 1 <= horizon < n:
        raise ValueError("Горизонт должен быть положительным и меньше длины ряда.")
    rows = df.assign(target_date=df.Date.shift(-horizon))
    # При отсутствии календаря биржи пропускаем цели с пропущенными
    # буднями. Это также исключит некоторые переходы через праздники.
    if intraday:
        # Файлы не содержат биржевой календарь. Для часа допускаем соседние
        # свечи в пределах трёх часов, включая переход через сессию.
        gaps = df.Date.diff()
        consecutive = gaps.le(pd.Timedelta(hours=3)) & gaps.gt(pd.Timedelta(0))
        good = pd.Series(np.r_[True, consecutive.iloc[1:].to_numpy()]).rolling(horizon).min().shift(-horizon)
    else:
        days = df.Date.to_numpy(dtype="datetime64[D]")
        steps = np.busday_count(days[:-1], days[1:])
        consecutive = (steps == 1) & np.is_busday(days[:-1]) & np.is_busday(days[1:])
        good = pd.Series(np.r_[True, consecutive]).rolling(horizon).min().shift(-horizon)
    for name in PRICES:
        rows["next_" + name] = df[name].shift(-horizon)
    parts = []
    for start, end in [(0, int(.70*n)), (int(.70*n), int(.85*n)), (int(.85*n), n)]:
        part = rows.iloc[start:max(start, end-horizon)].dropna(subset=FEATURES)
        part = part.loc[good.loc[part.index].eq(1)]
        if len(part) < 2:
            raise ValueError("Слишком мало примеров для этого горизонта.")
        parts.append(part)
    scaler = StandardScaler().fit(parts[0][FEATURES])
    inputs = [torch.tensor(scaler.transform(p[FEATURES]), dtype=torch.float32) for p in parts]
    return parts, inputs


def fit(model, inputs, targets, loss_fn):
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    best_loss = float("inf")
    best_weights = None
    for _ in range(200):
        model.train()
        optimizer.zero_grad()
        loss_fn(model(inputs[0]), targets[0]).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(inputs[1]), targets[1]).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = deepcopy(model.state_dict())
    if best_weights is None:
        raise ValueError("Ошибка обучения: проверьте масштаб исходных значений.")
    model.load_state_dict(best_weights)
    model.eval()
