import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.nn.functional import softplus

from sbrf_data import DEFAULT_DATA, FEATURES, PRICES, fit, load_hourly, load_sessions, prepare


class PriceMLP(nn.Module):
    """Архитектура script3.py с четырьмя выходами."""
    def __init__(self, activation=nn.LeakyReLU):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(FEATURES), 32), activation(),
                                 nn.Linear(32, 16), activation(), nn.Linear(16, 4))

    def forward(self, x):
        opening, closing, upper, lower = self.net(x).unbind(dim=1)
        high = torch.maximum(opening, closing) + softplus(upper)
        low = torch.minimum(opening, closing) - softplus(lower)
        return torch.stack([opening, high, low, closing], dim=1)


def run(path, intraday=False, output_name="prices", activation="leaky-relu"):
    df = load_hourly(path) if intraday else load_sessions(path)
    parts, inputs = prepare(df, 1, intraday=intraday)
    next_prices = ["next_" + p for p in PRICES]
    # Учим изменения в логарифмических процентах от известного закрытия.
    targets = [torch.tensor(100 * np.log(p[next_prices].to_numpy() /
                           p[["Close"]].to_numpy()), dtype=torch.float32) for p in parts[:2]]
    test = parts[2]
    activations = {"Leaky ReLU": nn.LeakyReLU, "ReLU": nn.ReLU}
    if activation != "both":
        name = "ReLU" if activation == "relu" else "Leaky ReLU"
        activations = {"MLP": activations[name]}
    predictions = {}
    for name, layer in activations.items():
        torch.manual_seed(42)
        model = PriceMLP(layer)
        fit(model, inputs, targets, nn.MSELoss())
        with torch.no_grad():
            relative = model(inputs[2]).double().numpy()
        predictions[name] = test[["Close"]].to_numpy() * np.exp(relative / 100)
    suffix = {"leaky-relu": "", "relu": "_relu", "both": "_activations"}
    output_name += suffix[activation]
    out = Path("results") / output_name
    out.mkdir(parents=True, exist_ok=True)
    report = test[["Date", "target_date"]].copy()
    scores = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for i, (name, ax) in enumerate(zip(PRICES, axes.flat)):
        actual = test["next_" + name]
        report["actual_" + name] = actual
        ax.plot(test.target_date, actual, label="Факт")
        methods = [(method, pred[:, i]) for method, pred in predictions.items()]
        methods.append(("Повтор свечи", test[name]))
        for method, pred in methods:
            report[method + "_" + name] = pred
            scores.append([name, method, mean_absolute_error(actual, pred),
                           np.sqrt(mean_squared_error(actual, pred)), r2_score(actual, pred),
                           (np.abs(actual - pred) / actual).mean() * 100])
            ax.plot(test.target_date, pred, label=method, linestyle="--")
        ax.set_title(name)
        ax.set_ylabel("Пункты")
    axes.flat[0].legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "ohlc.png", dpi=150)
    plt.close(fig)
    report.to_csv(out / "predictions.csv", index=False)
    metrics = pd.DataFrame(scores, columns=["Цена", "Метод", "MAE", "RMSE", "R2", "MAPE_%"])
    metrics.to_csv(out / "metrics.csv", index=False)
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--hourly", action="store_true")
    parser.add_argument("--five-minute", action="store_true")
    parser.add_argument("--activation", choices=["leaky-relu", "relu", "both"],
                        default="leaky-relu")
    args = parser.parse_args()
    if args.hourly and args.five_minute:
        parser.error("Укажите только один тип внутридневных данных.")
    run(args.data, intraday=args.hourly or args.five_minute,
        output_name="prices_5m" if args.five_minute else
        "prices_hourly" if args.hourly else "prices", activation=args.activation)
