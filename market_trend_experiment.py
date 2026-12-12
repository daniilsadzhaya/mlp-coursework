import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn

from market_trend_mlp import (
    CANDLE_FIELDS, CLASSES, CLASS_WEIGHTING, FEATURE_TRANSFORMS, NAMES, ROOT, SCALERS, WINDOW,
    class_weights, evaluate,
    candle_examples, examples, prepare_data, source_paths, split_dates, trend_model,
)
from sbrf_data import load_hourly


EXTENDED_FIELDS = CANDLE_FIELDS + ["return", "volatility"]
EPOCHS = (10, 25, 50, 100, 150, 200, 300, 400)
DEFAULT_HOURLY_CSV = Path("02 SBRF (Сбербанк)/SBRF 60 мин/001 SBRF-12.17_FT 60 мин.csv")


def compare_epochs(train_x, train_y, val_x, val_y, *, selection_metric="val_macro_f1",
                   hidden_size=32, epochs=EPOCHS, weighting="inverse", model_factory=None, seed=42,
                   early_stopping_patience=None, optimizer_factory=None, on_checkpoint=None,
                   class_multipliers=None):
    """Сравниваем точки по метрике или наблюдаем за ошибкой для ранней остановки."""
    early_stopping = early_stopping_patience is not None
    if early_stopping and early_stopping_patience < 1:
        raise ValueError("Для ранней остановки нужно хотя бы одно наблюдение без улучшения.")
    torch.manual_seed(seed)
    if model_factory is None:
        model = trend_model(train_x.shape[1], hidden_size)
    else:
        model = model_factory(train_x.shape[1])
    if optimizer_factory is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    else:
        optimizer = optimizer_factory(model.parameters())
    weights = class_weights(train_y, weighting)
    if class_multipliers is not None:
        weights = weights * torch.as_tensor(class_multipliers, dtype=weights.dtype)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    checkpoints = []
    best_score = -float("inf")
    checks_without_improvement = 0
    for epoch in range(1, max(epochs) + 1):
        model.train()
        optimizer.zero_grad()
        loss_fn(model(train_x), train_y).backward()
        optimizer.step()
        if epoch not in epochs:
            continue
        model.eval()
        with torch.no_grad():
            logits = model(val_x)
            val_pred = logits.argmax(dim=1).numpy()
            if early_stopping:
                train_loss = loss_fn(model(train_x), train_y).item()
                val_loss = loss_fn(logits, val_y).item()
                if not np.isfinite(val_loss):
                    raise ValueError("Ошибка на валидации перестала быть конечной.")
        _, recall, f1, _ = precision_recall_fscore_support(
            val_y, val_pred, labels=CLASSES, zero_division=0
        )
        metrics = dict(epochs=epoch, val_macro_f1=f1.mean(),
                       val_direction_f1=(f1[0] + f1[2]) / 2,
                       val_down_f1=f1[0], val_flat_f1=f1[1], val_up_f1=f1[2],
                       val_down_recall=recall[0], val_flat_recall=recall[1], val_up_recall=recall[2],
                       val_accuracy=accuracy_score(val_y, val_pred))
        if early_stopping:
            metrics.update(train_loss=train_loss, val_loss=val_loss)
        checkpoints.append(metrics)
        if on_checkpoint is not None:
            on_checkpoint(epoch, model)
        score = -val_loss if early_stopping else metrics[selection_metric]
        # При равенстве оставляем более раннюю контрольную точку.
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_weights = deepcopy(model.state_dict())
            checks_without_improvement = 0
        elif early_stopping:
            checks_without_improvement += 1
            if checks_without_improvement >= early_stopping_patience:
                break
    return checkpoints, best_epoch, best_weights


def run(root, out, *, hourly=False, hourly_csv=None, training_history=None, history_only=False,
        threshold_pct=None,
        direction_thresholds=None, input_size=None, selection_metric="val_macro_f1",
        hidden_size=32, epochs=EPOCHS, scaler_kind="standard", feature_transform="raw",
        weighting="inverse"):
    data_root = root
    if history_only and (not hourly or training_history is None):
        raise ValueError("Для обучения только на архиве нужен дополнительный часовой файл.")
    if hourly:
        if hourly_csv is None:
            paths = [root / DEFAULT_HOURLY_CSV]
        else:
            path = hourly_csv.resolve()
            paths = [path]
            data_root = path.parent
        candles = load_hourly(paths[0])
        extended = [candle_examples(candles, EXTENDED_FIELDS, hourly=True)]
        boundaries = split_dates(extended, by_day=True)
        if training_history is not None:
            history = load_hourly(training_history)
            if history.Symbol.iloc[0] != candles.Symbol.iloc[0]:
                raise ValueError("Дополнительная история должна относиться к тому же инструменту.")
            cutoff = boundaries[0] if history_only else candles.Date.min()
            history = history.loc[history.Date.lt(cutoff)]
            older_frame, older_raw = candle_examples(history, EXTENDED_FIELDS, hourly=True)
            if older_frame.empty:
                raise ValueError("Дополнительный файл не содержит подходящих более ранних примеров.")
            base_frame, base_raw = extended[0]
            if history_only:
                # Основной файл задаёт даты и содержит результаты проверки.
                # Его обучающие строки заменяются строками архива.
                keep = base_frame.forecast_date.ge(boundaries[0])
                base_frame, base_raw = base_frame.loc[keep], base_raw[keep]
            extended[0] = (pd.concat([older_frame, base_frame], ignore_index=True),
                           np.concatenate([older_raw, base_raw]))
    else:
        paths = source_paths(root)
        extended = [examples(path, EXTENDED_FIELDS) for path in paths]
        boundaries = split_dates([examples(path) for path in paths])
    # Для честного сравнения оба набора признаков используют одни и те же
    # строки. Первые окна с неопределённой волатильностью исключаем у обоих.
    datasets = []
    for frame, raw in extended:
        usable = np.isfinite(raw).all(axis=1)
        datasets.append((frame.loc[usable].reset_index(drop=True), raw[usable]))
    basic = [(frame, raw.reshape(-1, WINDOW, len(EXTENDED_FIELDS))
              [:, :, :len(CANDLE_FIELDS)].reshape(-1, WINDOW * len(CANDLE_FIELDS)))
             for frame, raw in datasets]

    sweep, variants = [], {}
    for fields, variant in [(CANDLE_FIELDS, basic), (EXTENDED_FIELDS, datasets)]:
        if input_size is not None and input_size != WINDOW * len(fields):
            continue
        x, y, report, metadata = prepare_data(data_root, paths, variant, *boundaries,
                                              threshold_pct=threshold_pct,
                                              direction_thresholds=direction_thresholds,
                                              scaler_kind=scaler_kind, fields=fields,
                                              feature_transform=feature_transform)
        checkpoints, best_epoch, best_weights = compare_epochs(
            x[0], y[0], x[1], y[1], selection_metric=selection_metric, hidden_size=hidden_size,
            epochs=epochs, weighting=weighting
        )
        size = x[0].shape[1]
        for row in checkpoints:
            sweep.append(dict(inputs=size, best_for_inputs=row["epochs"] == best_epoch, **row))
        variants[size] = dict(epoch=best_epoch, weights=best_weights, fields=fields,
                              test_x=x[2], test_y=y[2], report=report, instruments=metadata,
                              class_weights=class_weights(y[0], weighting).tolist())

    selection = pd.DataFrame(sweep)
    best = selection.sort_values([selection_metric, "epochs", "inputs"],
                                 ascending=[False, True, True]).iloc[0]
    best_size, best_epoch = int(best.inputs), int(best.epochs)
    selection["selected"] = selection.inputs.eq(best_size) & selection.epochs.eq(best_epoch)
    out.mkdir(parents=True, exist_ok=True)
    selection.to_csv(out / "validation_epochs.csv", index=False, encoding="utf-8-sig")

    # Итоговый тест выполняется только после выбора контрольных точек.
    result = variants[best_size]["report"].copy()
    result["actual"] = np.asarray(NAMES)[variants[best_size]["test_y"].numpy()]
    methods = []
    for size, variant in variants.items():
        if not result[variant["report"].columns].equals(variant["report"]):
            raise RuntimeError("Наборы признаков должны проверяться на одинаковых примерах.")
        name = f"mlp_{size}"
        model = trend_model(size, hidden_size)
        model.load_state_dict(variant["weights"])
        model.eval()
        with torch.no_grad():
            pred = model(variant["test_x"]).argmax(dim=1).numpy()
        result[name] = np.asarray(NAMES)[pred]
        methods.append(name)
    result.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")

    chosen = variants[best_size]
    torch.save({"weights": chosen["weights"], "fields": chosen["fields"], "inputs": best_size,
                "epoch": best_epoch, "window": WINDOW, "classes": NAMES,
                "selection_metric": selection_metric, "hidden_size": hidden_size,
                "weighting": weighting, "training_class_weights": chosen["class_weights"],
                "training_history": None if training_history is None else str(training_history),
                "history_only": history_only,
                "instruments": chosen["instruments"]}, out / "best_model.pt")
    print(selection.round(4).to_string(index=False))
    totals = np.sum([info["counts"] for info in chosen["instruments"].values()], axis=0)
    print(f"Train / validation / test: {totals.tolist()}")
    print(f"Validation from {pd.Timestamp(boundaries[0]).date()}, "
          f"test from {pd.Timestamp(boundaries[1]).date()}")
    for symbol, info in chosen["instruments"].items():
        if direction_thresholds is None:
            print(f"{symbol}: threshold ±{info['threshold_pct']:.4f}%")
        else:
            print(f"{symbol}: thresholds -{info['down_threshold_pct']:g}% / "
                  f"+{info['up_threshold_pct']:g}%")
    print(f"Selected: {best_size} inputs, {best_epoch} epochs")
    evaluate(result, out, methods=[*methods, "baseline"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнение числа входов и эпох для MLP тренда.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--hourly", action="store_true", help="Сравнить модели на часовых свечах Сбера.")
    parser.add_argument("--hourly-csv", type=Path, help="Свой часовой CSV в формате проекта.")
    parser.add_argument("--training-history", type=Path,
                        help="Дополнительные часовые свечи, предшествующие основному файлу.")
    thresholds = parser.add_mutually_exclusive_group()
    thresholds.add_argument("--threshold-pct", type=float,
                            help="Фиксированный порог в процентах, например 0.20.")
    thresholds.add_argument("--direction-thresholds", nargs=2, type=float, metavar=("DOWN", "UP"),
                            help="Положительные величины порогов падения и роста в процентах.")
    parser.add_argument("--inputs", type=int, choices=[50, 70], help="Проверить только один размер входа.")
    parser.add_argument("--select-direction", action="store_true",
                        help="Выбирать эпоху по среднему F1 роста и падения на валидации.")
    parser.add_argument("--hidden-size", type=int, default=32, help="Число нейронов в скрытом слое.")
    parser.add_argument("--scaler", choices=SCALERS, default="standard",
                        help="Способ масштабирования входных данных.")
    parser.add_argument("--feature-transform", choices=FEATURE_TRANSFORMS, default="raw",
                        help="Преобразование значений свечи перед масштабированием.")
    parser.add_argument("--fixed-epochs", type=int, help="Проверить ровно указанное число эпох.")
    parser.add_argument("--class-weighting", choices=CLASS_WEIGHTING, default="inverse",
                        help="Веса классов: обратные частоте, их корень или одинаковые.")
    args = parser.parse_args()
    if args.fixed_epochs is not None and args.fixed_epochs < 1:
        parser.error("--fixed-epochs должен быть положительным целым числом.")
    if args.hidden_size < 1:
        parser.error("--hidden-size должен быть положительным целым числом.")
    if args.threshold_pct is not None and (not np.isfinite(args.threshold_pct) or args.threshold_pct <= 0):
        parser.error("--threshold-pct должен быть конечным положительным числом.")
    if args.direction_thresholds is not None and not all(
        np.isfinite(t) and t > 0 for t in args.direction_thresholds
    ):
        parser.error("--direction-thresholds требует два конечных положительных числа.")
    hourly_mode = args.hourly or args.hourly_csv is not None
    if args.training_history is not None and not hourly_mode:
        parser.error("--training-history требует --hourly или --hourly-csv.")
    default_out = "market_trend_hourly" if hourly_mode else "market_trend_experiment"
    if args.hourly_csv is not None:
        default_out += f"_{args.hourly_csv.stem}"
    if args.training_history is not None:
        default_out += f"_with_{args.training_history.stem}"
    if args.threshold_pct is not None:
        default_out += f"_threshold_{args.threshold_pct:g}"
    if args.direction_thresholds is not None:
        down, up = args.direction_thresholds
        default_out += f"_down_{down:g}_up_{up:g}"
    if args.inputs is not None:
        default_out += f"_inputs_{args.inputs}"
    if args.select_direction:
        default_out += "_direction"
    if args.hidden_size != 32:
        default_out += f"_hidden_{args.hidden_size}"
    if args.scaler != "standard":
        default_out += f"_{args.scaler}"
    if args.feature_transform != "raw":
        default_out += f"_{args.feature_transform}"
    if args.fixed_epochs is not None:
        default_out += f"_epochs_{args.fixed_epochs}"
    if args.class_weighting != "inverse":
        default_out += f"_weights_{args.class_weighting}"
    run(args.root, args.out or Path("results") / default_out, hourly=hourly_mode,
        hourly_csv=args.hourly_csv, training_history=args.training_history,
        threshold_pct=args.threshold_pct, direction_thresholds=args.direction_thresholds,
        input_size=args.inputs,
        selection_metric="val_direction_f1" if args.select_direction else "val_macro_f1",
        hidden_size=args.hidden_size, scaler_kind=args.scaler, feature_transform=args.feature_transform,
        epochs=(args.fixed_epochs,) if args.fixed_epochs is not None else EPOCHS,
        weighting=args.class_weighting)
