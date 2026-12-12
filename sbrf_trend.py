import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn

from sbrf_data import DEFAULT_DATA, FEATURES, fit, load_sessions, prepare


NAMES = ["Обвал", "Боковик", "Рост"]


def run(path, horizon):
    parts, inputs = prepare(load_sessions(path), horizon)
    changes = [100 * (p.next_Close / p.Close - 1) for p in parts]
    threshold = changes[0].abs().quantile(.80)
    labels = [np.select([r < -threshold, r > threshold], [0, 2], default=1)
              for r in changes]
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(len(FEATURES), 16), nn.LeakyReLU(), nn.Linear(16, 3))
    targets = [torch.as_tensor(y, dtype=torch.long) for y in labels[:2]]
    fit(model, inputs, targets, nn.CrossEntropyLoss())
    with torch.no_grad():
        predicted = model(inputs[2]).argmax(dim=1).numpy()
    majority = np.bincount(labels[0], minlength=3).argmax()
    baseline = np.full_like(predicted, majority)
    out = Path("results") / f"trend_{horizon}"
    out.mkdir(parents=True, exist_ok=True)
    report = parts[2][["Date", "target_date"]].copy()
    report["change_pct"] = changes[2]
    report["threshold_pct"] = threshold
    for column, codes in [("actual", labels[2]), ("MLP", predicted), ("baseline", baseline)]:
        report[column] = np.array(NAMES)[codes]
    report.to_csv(out / "predictions.csv", index=False)
    print(f"Горизонт {horizon}, порог ±{threshold:.3f}%, примеры {[len(p) for p in parts]}")
    summary = []
    for name, result in [("MLP", predicted), ("baseline", baseline)]:
        metrics = classification_report(labels[2], result, labels=[0, 1, 2],
                                        target_names=NAMES, output_dict=True, zero_division=0)
        matrix = pd.DataFrame(confusion_matrix(labels[2], result, labels=[0, 1, 2]),
                              index=NAMES, columns=NAMES)
        table = pd.DataFrame([metrics[k] for k in NAMES], index=NAMES)
        accuracy = accuracy_score(labels[2], result)
        macro = f1_score(labels[2], result, labels=[0, 1, 2], average="macro", zero_division=0)
        summary.append({"Модель": name, "Accuracy": accuracy, "macro-F1": macro})
        print(f"{name}: accuracy={accuracy:.3f}, macro-F1={macro:.3f}")
        print(table.round(3), matrix, sep="\n")
        table.to_csv(out / f"{name}_metrics.csv")
        matrix.to_csv(out / f"{name}_confusion.csv", index_label="Факт / прогноз")
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--horizon", type=int, required=True, help="Сколько сессий до ответа")
    args = parser.parse_args()
    run(args.data, args.horizon)
