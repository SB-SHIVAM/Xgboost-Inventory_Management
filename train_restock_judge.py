"""Train an XGBoost classifier that judges REORDER_NOW / OVERSTOCK / OK."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

CLASSES = ["OK", "OVERSTOCK", "REORDER_NOW"]
DROP = {"date", "itemID", "product_name"}
CATEGORICAL = ("category", "demand_pattern")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data") / "restock_training.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_judge"))
    parser.add_argument("--test-start", default="2025-07-01", help="First date of the test period.")
    return parser.parse_args()


def features(frame: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in frame.columns if not c.startswith("label_") and c not in DROP]
    x = frame[cols].copy()
    for c in CATEGORICAL:
        x[c] = x[c].astype("category")
    return x


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.input)
    x = features(data)
    y = data["label_action"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    train, test = (data["date"] < args.test_start).to_numpy(), (data["date"] >= args.test_start).to_numpy()
    if not train.any() or not test.any():
        raise ValueError("--test-start must leave rows on both sides of the split.")

    model = XGBClassifier(
        objective="multi:softprob",
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        tree_method="hist",
        enable_categorical=True,
        n_jobs=-1,
        random_state=42,
    )
    # Balanced weights so the rare REORDER_NOW class is not ignored.
    model.fit(x[train], y[train], sample_weight=compute_sample_weight("balanced", y[train]))

    pred = model.predict(x[test])
    rule = np.select(
        [data["est_days_of_cover"] < data["lead_time_days"] + 7, data["est_days_of_cover"] > 90],
        [2, 1],
        0,
    )[test]
    report = classification_report(y[test], pred, target_names=CLASSES, digits=3, output_dict=True)
    metrics = {
        "test_start": args.test_start,
        "train_rows": int(train.sum()),
        "test_rows": int(test.sum()),
        "macro_f1_xgboost": f1_score(y[test], pred, average="macro"),
        "macro_f1_rule_of_thumb": f1_score(y[test], rule, average="macro"),
        "per_class": {c: report[c] for c in CLASSES},
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(y[test], pred).tolist(),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(args.output_dir / "restock_judge_model.json")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    importance = pd.Series(model.feature_importances_, index=x.columns).sort_values(ascending=False)

    print(classification_report(y[test], pred, target_names=CLASSES, digits=3))
    print(f"XGBoost macro-F1: {metrics['macro_f1_xgboost']:.3f}   "
          f"rule-of-thumb macro-F1: {metrics['macro_f1_rule_of_thumb']:.3f}")
    print("Top features:", ", ".join(importance.index[:8]))
    print(f"Outputs written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
