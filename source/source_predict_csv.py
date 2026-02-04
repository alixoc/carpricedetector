import csv
import json
from pathlib import Path

MODEL_PATH = Path("models/linear_regression_model.json")
INPUT_CSV = Path("data/cars_to_predict.csv")
OUTPUT_CSV = Path("data/predictions.csv")


def standardize(x, mean, std):
    return [(x[i] - mean[i]) / std[i] for i in range(len(x))]


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train first: python src/train.py")
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    model = json.load(MODEL_PATH.open("r", encoding="utf-8"))
    features = model["features"]
    mean = model["mean"]
    std = model["std"]
    w = model["weights"]
    b = model["bias"]

    with INPUT_CSV.open("r", newline="", encoding="utf-8") as fin, OUTPUT_CSV.open("w", newline="", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        fieldnames = features + ["predicted_price"]
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            raw_x = [float(row[f]) for f in features]
            x_std = standardize(raw_x, mean, std)
            pred = sum(w[i] * x_std[i] for i in range(len(w))) + b

            out_row = {f: row[f] for f in features}
            out_row["predicted_price"] = f"{pred:.2f}"
            writer.writerow(out_row)

    print(f"Done. Saved predictions to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()