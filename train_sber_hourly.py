"""Воспроизвести обучение часовой модели SBER на подготовленной сводке свечей."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from market_trend_experiment import compare_epochs
from market_trend_mlp import candle_examples, prepare_data
from sber_signal_policy import fit_context
from sbrf_data import load_hourly


def train_checkpoint(path, template, validation_start, test_start):
    candles = load_hourly(path)
    symbol = candles.Symbol.iloc[0]
    if symbol not in template["instruments"]:
        raise ValueError(f"Для {symbol} в шаблоне нет параметров. Нужен CSV SBER.")
    fields = template["fields"]
    frame, raw = candle_examples(candles, fields, intraday_minutes=template["interval_minutes"])
    days = candles.Date.dt.normalize().drop_duplicates()
    if len(days) <= 14:
        raise ValueError("Для воспроизведения опыта нужно больше 14 торговых дат.")
    # В итоговом опыте первые 14 дат оставили для прогрева при сравнении с ATR.
    available = frame.forecast_date.ge(days.iloc[14]).to_numpy() & np.isfinite(raw).all(axis=1)
    frame, raw = frame.loc[available].reset_index(drop=True), raw[available]
    threshold = template["instruments"][symbol]["threshold_pct"]
    x, y, _, instruments = prepare_data(path.parent, [path], [(frame, raw)], validation_start, test_start,
                                        threshold_pct=threshold, fields=fields)
    _, _, weights = compare_epochs(x[0], y[0], x[1], y[1], hidden_size=template["hidden_size"],
                                    epochs=(template["epochs"],), weighting=template["weighting"],
                                    seed=template["seed"], selection_metric="val_direction_f1",
                                    optimizer_factory=partial(torch.optim.Adam, lr=template["lr"]))
    train_mask = frame.target_date.lt(validation_start)
    hours = frame.loc[train_mask, "forecast_date"].dt.hour.to_numpy()
    volatility = raw[train_mask, -len(fields) + fields.index("volatility")]
    moves = frame.loc[train_mask, "return_pct"].abs().gt(template["evaluation_threshold_pct"]).to_numpy()
    context = fit_context(hours, volatility, moves)
    return dict(template, weights=weights, instruments=instruments, context=context)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Объединённые часовые OHLCV по SBER.")
    parser.add_argument("--template", type=Path, default=Path("models/sber_hourly_growth.pt"))
    parser.add_argument("--validation-start", type=pd.Timestamp, default=pd.Timestamp("2026-10-12"))
    parser.add_argument("--test-start", type=pd.Timestamp, default=pd.Timestamp("2026-10-28"))
    parser.add_argument("--out", type=Path, default=Path("results/sber_hourly_retrained.pt"))
    args = parser.parse_args()
    if args.validation_start >= args.test_start:
        parser.error("Валидация должна начинаться раньше теста.")
    template = torch.load(args.template, map_location="cpu", weights_only=True)
    checkpoint = train_checkpoint(args.csv.resolve(), template, args.validation_start, args.test_start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.out)
    print(f"Модель сохранена в {args.out}.")
