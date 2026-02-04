import argparse
import json
from pathlib import Path

from source.features import BASE_FEATURES, make_full_feature_row

MODEL_PATH = Path("models/linear_regression_model.json")

DEFAULT_USD_TO_PKR = 280.0  # change anytime (example rate)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train first: python -m source.train")
    with MODEL_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def standardize(x, mean, std):
    return [(x[i] - mean[i]) / std[i] for i in range(len(x))]


def predict_and_explain(model, base_values_in_order):
    full_x = make_full_feature_row(base_values_in_order)

    mean = model["mean"]
    std = model["std"]
    w = model["weights"]
    b = model["bias"]
    feature_names = model["all_features"]

    x_std = standardize(full_x, mean, std)
    contributions = [w[i] * x_std[i] for i in range(len(w))]
    y_usd = sum(contributions) + b

    ranked = sorted(zip(feature_names, contributions), key=lambda t: abs(t[1]), reverse=True)
    return y_usd, ranked[:6]


def main():
    model = load_model()

    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-size", type=float, default=None)
    parser.add_argument("--horsepower", type=float, default=None)
    parser.add_argument("--curb-weight", type=float, default=None)
    parser.add_argument("--city-mpg", type=float, default=None)
    parser.add_argument("--highway-mpg", type=float, default=None)
    parser.add_argument("--usd-to-pkr", type=float, default=DEFAULT_USD_TO_PKR)
    args = parser.parse_args()

    inputs = {
        "engine-size": args.engine_size,
        "horsepower": args.horsepower,
        "curb-weight": args.curb_weight,
        "city-mpg": args.city_mpg,
        "highway-mpg": args.highway_mpg,
    }

    for name in BASE_FEATURES:
        if inputs[name] is None:
            inputs[name] = float(input(f"Enter {name}: "))

    base_vals = [inputs[name] for name in BASE_FEATURES]
    usd_price, top = predict_and_explain(model, base_vals)

    pkr_price = usd_price * args.usd_to_pkr

    print("\nBase input features:")
    for k in BASE_FEATURES:
        print(f"  {k}: {inputs[k]}")

    print(f"\nPredicted Price (USD): {usd_price:.2f}")
    print(f"Predicted Price (PKR): {pkr_price:,.0f}  (rate={args.usd_to_pkr})")

    print("\nTop contributors (approx, in USD units):")
    for fname, contrib in top:
        sign = "+" if contrib >= 0 else "-"
        print(f"  {fname:18s} {sign}{abs(contrib):.2f}")


if __name__ == "__main__":
    main()