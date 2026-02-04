from __future__ import annotations

import csv
import json
import math
import random
import sys
import urllib.request
from pathlib import Path

from source.features import BASE_FEATURES, ENGINEERED, all_feature_names, make_full_feature_row

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data"

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

RAW_CSV_PATH = DATA_DIR / "imports-85.data"
MODEL_PATH = MODELS_DIR / "linear_regression_model.json"

COLUMNS = [
    "symboling", "normalized-losses", "make", "fuel-type", "aspiration",
    "num-of-doors", "body-style", "drive-wheels", "engine-location",
    "wheel-base", "length", "width", "height", "curb-weight", "engine-type",
    "num-of-cylinders", "engine-size", "fuel-system", "bore", "stroke",
    "compression-ratio", "horsepower", "peak-rpm", "city-mpg", "highway-mpg",
    "price"
]
COL_INDEX = {name: i for i, name in enumerate(COLUMNS)}
TARGET = "price"


def download_dataset() -> None:
    if RAW_CSV_PATH.exists():
        return
    print(f"Downloading dataset to: {RAW_CSV_PATH}")
    urllib.request.urlretrieve(DATA_URL, RAW_CSV_PATH)


def to_float(value: str) -> float | None:
    value = value.strip()
    if value == "" or value == "?":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_clean_data() -> tuple[list[list[float]], list[float]]:
    X: list[list[float]] = []
    y: list[float] = []

    with RAW_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) != len(COLUMNS):
                continue

            price = to_float(row[COL_INDEX[TARGET]])
            if price is None:
                continue

            base_vals: list[float] = []
            ok = True
            for feat in BASE_FEATURES:
                v = to_float(row[COL_INDEX[feat]])
                if v is None:
                    ok = False
                    break
                base_vals.append(v)

            if not ok:
                continue

            try:
                full_row = make_full_feature_row(base_vals)
            except ValueError:
                continue

            X.append(full_row)
            y.append(price)

    return X, y


def train_test_split(X, y, test_size=0.2, seed=42):
    n = len(y)
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    split = int(n * (1 - test_size))

    train_idx = indices[:split]
    test_idx = indices[split:]

    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def std(values: list[float], mu: float) -> float:
    var = sum((v - mu) ** 2 for v in values) / len(values)
    s = math.sqrt(var)
    return s if s != 0 else 1.0


def standardize_matrix(X: list[list[float]], mus: list[float], sigmas: list[float]) -> list[list[float]]:
    return [[(row[j] - mus[j]) / sigmas[j] for j in range(len(row))] for row in X]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def predict_one_standardized(x_std: list[float], w: list[float], b: float) -> float:
    return dot(w, x_std) + b


def compute_metrics(y_true: list[float], y_pred: list[float]) -> dict:
    n = len(y_true)
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n
    mse = sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / n
    rmse = math.sqrt(mse)

    y_mu = sum(y_true) / n
    ss_tot = sum((v - y_mu) ** 2 for v in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def train_linear_regression_gd(X_train_std, y_train, lr=0.05, epochs=6000):
    n = len(y_train)
    d = len(X_train_std[0])
    w = [0.0] * d
    b = 0.0

    for epoch in range(1, epochs + 1):
        dw = [0.0] * d
        db = 0.0
        loss_sum = 0.0

        for x, y in zip(X_train_std, y_train):
            pred = predict_one_standardized(x, w, b)
            err = pred - y
            loss_sum += err * err
            for j in range(d):
                dw[j] += err * x[j]
            db += err

        factor = 2.0 / n
        for j in range(d):
            w[j] -= lr * factor * dw[j]
        b -= lr * factor * db

        if epoch % 600 == 0:
            print(f"Epoch {epoch}/{epochs} - Train MSE: {loss_sum / n:.2f}")

    return w, b


def print_weight_ranking(feature_names: list[str], w: list[float], top_k: int = 10) -> None:
    pairs = sorted(zip(feature_names, w), key=lambda t: abs(t[1]), reverse=True)
    print("\n=== Top features by |weight| (standardized) ===")
    for name, weight in pairs[:top_k]:
        direction = "increases" if weight > 0 else "decreases"
        print(f"{name:18s}  weight={weight: .4f}  -> {direction} predicted price")


def main():
    print("Python:", sys.version.replace("\n", " "))
    download_dataset()

    X, y = load_clean_data()
    if len(y) < 30:
        raise RuntimeError("Not enough clean rows after removing missing values.")

    feature_names = all_feature_names()
    print(f"Loaded clean rows: {len(y)}")
    print("Base features:", BASE_FEATURES)
    print("Engineered features:")
    for f in ENGINEERED:
        print(f"  - {f['name']}: {f['description']}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=42)

    # standardize using TRAIN only
    d = len(feature_names)
    mus, sigmas = [], []
    for j in range(d):
        col = [row[j] for row in X_train]
        mu = mean(col)
        s = std(col, mu)
        mus.append(mu)
        sigmas.append(s)

    X_train_std = standardize_matrix(X_train, mus, sigmas)
    X_test_std = standardize_matrix(X_test, mus, sigmas)

    w, b = train_linear_regression_gd(X_train_std, y_train, lr=0.05, epochs=6000)

    y_pred_test = [predict_one_standardized(x, w, b) for x in X_test_std]
    metrics = compute_metrics(y_test, y_pred_test)

    print("\n=== Test Metrics ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    print_weight_ranking(feature_names, w, top_k=10)

    model = {
        "model_type": "linear_regression_gradient_descent",
        "base_features": BASE_FEATURES,
        "engineered_features": ENGINEERED,
        "all_features": feature_names,
        "mean": mus,
        "std": sigmas,
        "weights": w,
        "bias": b,
        "metrics_test": metrics,
        "python_version": sys.version,
        "dataset": "UCI Automobile imports-85",
    }

    with MODEL_PATH.open("w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)

    print(f"\nSaved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()