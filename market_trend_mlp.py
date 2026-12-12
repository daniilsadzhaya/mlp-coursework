import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from torch import nn

from sbrf_data import PRICES, fit, load_sessions
from sbrf_trend import NAMES


ROOT = Path.cwd()
CANDLE_FIELDS = PRICES + ["Volume"]
WINDOW = 10
CLASSES = [0, 1, 2]
RANGE_FIELD = "candle_range_pct"
SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}
FEATURE_TRANSFORMS = ("raw", "log-volume", "relative-prices")
CLASS_WEIGHTING = ("inverse", "sqrt", "equal")


def examples(path, fields=CANDLE_FIELDS):
    candles = load_sessions(path)
    if not candles.Time.eq("23:59:59").all():
        raise ValueError(f"Ожидались дневные свечи: {path}")
    return candle_examples(candles, fields)


def candle_examples(candles, fields, *, hourly=False, intraday_minutes=None):
    if RANGE_FIELD in fields:
        candles = candles.assign(
            candle_range_pct=100 * (candles.High - candles.Low) / candles.Close
        )
    values = candles[fields].to_numpy(dtype=float)
    closes = candles.Close.to_numpy(dtype=float)
    dates = candles.Date.to_numpy()
    days = dates.astype("datetime64[D]")
    if hourly or intraday_minutes is not None:
        step = 60 if intraday_minutes is None else intraday_minutes
        # Прогноз на один интервал без перехода на следующую календарную дату.
        consecutive = ((dates[1:] - dates[:-1] == np.timedelta64(step, "m"))
                       & (days[1:] == days[:-1]))
    else:
        # Цель — следующий будний день из файла. Разрывы пропускаем.
        consecutive = ((np.busday_count(days[:-1], days[1:]) == 1)
                       & np.is_busday(days[:-1]) & np.is_busday(days[1:]))
    rows = []
    windows = []
    for i in range(WINDOW - 1, len(candles) - 1):
        if not consecutive[i]:
            continue
        start = i - WINDOW + 1
        rows.append((dates[start], dates[i], dates[i + 1],
                     100 * (closes[i + 1] / closes[i] - 1)))
        windows.append(values[start:i + 1].reshape(-1))
    frame = pd.DataFrame(rows, columns=["window_start", "forecast_date", "target_date", "return_pct"])
    frame["symbol"] = candles.Symbol.iloc[0]
    return frame, np.asarray(windows).reshape(-1, WINDOW * len(fields))


def trend_model(input_size=WINDOW * len(CANDLE_FIELDS), hidden_size=32):
    return nn.Sequential(nn.Linear(input_size, hidden_size), nn.LeakyReLU(),
                         nn.Linear(hidden_size, len(CLASSES)))


def evaluate(predictions, out, methods=("mlp", "baseline")):
    summary, by_class, confusion = [], [], []
    groups = [("ALL", predictions), *predictions.groupby("symbol")]
    for symbol, test in groups:
        for method in methods:
            actual, pred = test.actual, test[method]
            report = classification_report(actual, pred, labels=NAMES, output_dict=True,
                                           zero_division=0)
            summary.append(dict(symbol=symbol, method=method, n_test=len(test),
                                accuracy=accuracy_score(actual, pred),
                                macro_f1=f1_score(actual, pred, labels=NAMES, average="macro",
                                                  zero_division=0)))
            for name in NAMES:
                by_class.append(dict(symbol=symbol, method=method, label=name, **report[name]))
            matrix = confusion_matrix(actual, pred, labels=NAMES)
            for i, actual_name in enumerate(NAMES):
                for j, predicted_name in enumerate(NAMES):
                    confusion.append(dict(symbol=symbol, method=method, actual=actual_name,
                                          predicted=predicted_name, count=matrix[i, j]))
    metrics = pd.DataFrame(summary)
    metrics.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_class).to_csv(out / "class_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion).to_csv(out / "confusion.csv", index=False, encoding="utf-8-sig")
    print(metrics.round(4).to_string(index=False))


def source_paths(root):
    paths = sorted(root.glob("*/*день/001 *-12.17_FT.csv"))
    if len(paths) < 4:
        raise ValueError(f"Нужно минимум четыре дневных файла, обнаружено {len(paths)}.")
    return paths


def split_dates(datasets, *, by_day=False):
    dates = np.unique(np.concatenate([frame.target_date.to_numpy() for frame, _ in datasets]))
    if by_day:
        dates = np.unique(dates.astype("datetime64[D]"))
    return dates[int(.70 * len(dates))], dates[int(.85 * len(dates))]


def transform_windows(raw, fields, feature_transform):
    if feature_transform == "raw":
        return raw
    windows = raw.reshape(-1, WINDOW, len(fields)).copy()
    if feature_transform == "log-volume":
        volume = fields.index("Volume")
        windows[:, :, volume] = np.log1p(windows[:, :, volume])
    elif feature_transform == "relative-prices":
        columns = [fields.index(name) for name in PRICES]
        # На момент прогноза Close последней входной свечи уже известен.
        close = windows[:, -1, fields.index("Close")][:, None, None]
        windows[:, :, columns] = 100 * (windows[:, :, columns] / close - 1)
    else:
        raise ValueError(f"Неизвестное преобразование входов: {feature_transform}")
    return windows.reshape(raw.shape)


def saved_transform(raw, fields, saved):
    values = transform_windows(raw, fields, saved.get("feature_transform", "raw"))
    if saved.get("scaler") == "minmax":
        return values * saved["scale"] + saved["offset"]
    center = saved["center"] if "center" in saved else saved["mean"]
    return (values - center) / saved["scale"]


def prepare_data(root, paths, datasets, val_start, test_start, *, threshold_pct=None,
                 direction_thresholds=None, scaler_kind="standard", fields=CANDLE_FIELDS,
                 feature_transform="raw"):
    inputs = [[], [], []]
    labels = [[], [], []]
    reports, metadata = [], {}
    for path, (frame, raw) in zip(paths, datasets):
        symbol = frame.symbol.iloc[0]
        # Обе даты примера лежат в одном периоде. Прошлые входные свечи
        # в первых окнах валидации или теста уже известны.
        train = frame.target_date < val_start
        validation = (frame.forecast_date >= val_start) & (frame.target_date < test_start)
        test = frame.forecast_date >= test_start
        masks = [train, validation, test]
        if min(int(mask.sum()) for mask in masks) < 2:
            raise ValueError(f"Слишком мало примеров в одном из периодов: {symbol}")
        raw = transform_windows(raw, fields, feature_transform)
        scaler = SCALERS[scaler_kind]().fit(raw[train])
        if scaler_kind == "standard":
            location = {"mean": scaler.mean_.tolist()}
        elif scaler_kind == "robust":
            location = {"center": scaler.center_.tolist(), "scaler": scaler_kind}
        else:
            location = {"offset": scaler.min_.tolist(), "scaler": scaler_kind}
        if direction_thresholds is None:
            threshold = (frame.loc[train, "return_pct"].abs().quantile(.80)
                         if threshold_pct is None else threshold_pct)
            down, up = threshold, threshold
            limits = {"threshold_pct": float(threshold)}
        else:
            down, up = direction_thresholds
            limits = {"down_threshold_pct": float(down), "up_threshold_pct": float(up)}
        change = frame.return_pct
        classes = np.select([change < -down, change > up], [0, 2], default=1)
        majority = int(np.bincount(classes[train], minlength=3).argmax())
        for i, mask in enumerate(masks):
            inputs[i].append(scaler.transform(raw[mask]))
            labels[i].append(classes[mask])
        report = frame.loc[test].assign(**limits)
        report["baseline"] = NAMES[majority]
        reports.append(report)
        metadata[symbol] = {"file": str(path.relative_to(root)), **limits, **location,
                            "scale": scaler.scale_.tolist(), "feature_transform": feature_transform,
                            "counts": [int(mask.sum()) for mask in masks]}

    x = [torch.tensor(np.concatenate(part), dtype=torch.float32) for part in inputs]
    y = [torch.tensor(np.concatenate(part), dtype=torch.long) for part in labels]
    return x, y, pd.concat(reports, ignore_index=True), metadata


def class_weights(train_labels, kind="inverse"):
    counts = torch.bincount(train_labels, minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("В обучении должны присутствовать все три класса.")
    # Редкие классы получают больший вес, рассчитанный по обучению.
    weights = counts.sum() / (len(CLASSES) * counts)
    if kind == "inverse":
        return weights
    if kind == "sqrt":
        return weights.sqrt()
    if kind == "equal":
        return torch.ones_like(weights)
    raise ValueError(f"Неизвестный способ взвешивания классов: {kind}")


def run(root, out):
    paths = source_paths(root)
    datasets = [examples(path) for path in paths]
    val_start, test_start = split_dates(datasets)
    x, y, predictions, metadata = prepare_data(root, paths, datasets, val_start, test_start)
    torch.manual_seed(42)
    model = trend_model()
    fit(model, x, y[:2], nn.CrossEntropyLoss(weight=class_weights(y[0])))
    with torch.no_grad():
        pred = model(x[2]).argmax(dim=1).numpy()
    predictions["actual"] = np.asarray(NAMES)[y[2].numpy()]
    predictions["mlp"] = np.asarray(NAMES)[pred]
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    torch.save({"weights": model.state_dict(), "instruments": metadata,
                "fields": CANDLE_FIELDS, "window": WINDOW, "classes": NAMES},
               out / "model.pt")
    print(f"Validation from {pd.Timestamp(val_start).date()}, test from {pd.Timestamp(test_start).date()}")
    print(f"Train / validation / test: {[len(part) for part in y]}")
    for symbol, info in metadata.items():
        print(f"{symbol}: {info['counts']}, threshold {info['threshold_pct']:.3f}%")
    evaluate(predictions, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Классификация тренда по 10 дневным свечам.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("results/market_trend"))
    args = parser.parse_args()
    run(args.root, args.out)
