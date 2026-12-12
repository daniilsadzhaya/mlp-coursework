"""Запустить итоговую часовую модель SBER на готовом CSV без переобучения."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from market_trend_mlp import candle_examples, saved_transform, trend_model
from sber_signal_policy import choose_signal, transform_context
from sbrf_data import load_hourly


def predict_candles(candles, checkpoint, from_date=None, *, up_bonus=None):
    symbol = candles.Symbol.iloc[0]
    if symbol not in checkpoint["instruments"]:
        raise ValueError(f"В модели нет параметров для {symbol}.")
    fields = checkpoint["fields"]
    interval = checkpoint["interval_minutes"]
    if from_date is None:
        origin = candles.Date.iloc[-1]
        target = origin + pd.Timedelta(minutes=interval)
        if target.normalize() != origin.normalize():
            raise ValueError("Следующий час выходит за пределы той же даты. Укажите более раннюю свечу через --as-of.")
        window = candles.tail(checkpoint["window"])
        raw = window[fields].to_numpy().reshape(1, -1)
        frame = pd.DataFrame(dict(forecast_date=[origin], target_date=[target], symbol=[symbol]))
    else:
        frame, raw = candle_examples(candles, fields, intraday_minutes=interval)
        keep = frame.target_date.ge(from_date).to_numpy() & np.isfinite(raw).all(axis=1)
        frame, raw = frame.loc[keep].reset_index(drop=True), raw[keep]
    if len(frame) == 0 or raw.shape[1] != checkpoint["inputs"] or not np.isfinite(raw).all():
        raise ValueError("Нужно достаточно закрытых часовых свечей для окна и расчёта волатильности.")

    values = saved_transform(raw, fields, checkpoint["instruments"][symbol])
    volatility = raw[:, -len(fields) + fields.index("volatility")]
    context = transform_context(frame.forecast_date.dt.hour.to_numpy(), volatility, checkpoint["context"])
    model = trend_model(checkpoint["inputs"], checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    with torch.inference_mode():
        logits = model(torch.tensor(values, dtype=torch.float32)).numpy()
    rule = np.asarray(checkpoint["session_rule"])[None, :]
    bonus = checkpoint.get("up_bonus", 0.0) if up_bonus is None else up_bonus
    codes, filtered = choose_signal(logits, context, rule, checkpoint["veto_coefficients"],
                                    checkpoint["veto_down_limit"], checkpoint["veto_up_limit"], up_bonus=bonus)
    names = np.asarray(checkpoint["classes"])
    cutoff = checkpoint["evaluation_threshold_pct"]
    result = frame.assign(prediction=names[codes], filtered_to_flat=filtered, evaluation_threshold_pct=cutoff)
    if from_date is not None:
        labels = np.select([result.return_pct.lt(-cutoff), result.return_pct.gt(cutoff)], [0, 2], default=1)
        result["actual"] = names[labels]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Часовые OHLCV в формате проекта.")
    parser.add_argument("--model", type=Path, default=Path("model.pt"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-date", type=pd.Timestamp, help="Первая дата для исторической проверки.")
    mode.add_argument("--as-of", type=pd.Timestamp, help="Прогноз по последней закрытой свече на указанный момент.")
    parser.add_argument("--up-bonus", type=float, help="Переопределить поправку для роста из модели.")
    parser.add_argument("--out", type=Path, help="Файл для сохранения прогнозов.")
    args = parser.parse_args()
    if args.up_bonus is not None and (not np.isfinite(args.up_bonus) or args.up_bonus < 0):
        parser.error("--up-bonus должен быть конечным неотрицательным числом.")
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    candles = load_hourly(args.csv)
    if args.as_of is not None:
        candles = candles.loc[candles.Date.le(args.as_of)]
        if candles.empty:
            parser.error("К указанному моменту в файле ещё нет свечей.")
    report = predict_candles(candles, checkpoint, args.from_date, up_bonus=args.up_bonus)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"Сохранено прогнозов: {len(report)}")
    else:
        print(report.to_string(index=False))
