import json
import tkinter as tk
from tkinter import messagebox
from pathlib import Path

from source.features import BASE_FEATURES, make_full_feature_row

MODEL_PATH = Path("models/linear_regression_model.json")


def standardize(x, mean, std):
    return [(x[i] - mean[i]) / std[i] for i in range(len(x))]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train first: python -m src.train")
    return json.load(MODEL_PATH.open("r", encoding="utf-8"))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Car Price Predictor (Python stdlib)")
        self.geometry("560x420")

        self.model = load_model()

        title = tk.Label(self, text="Car Price Prediction", font=("Segoe UI", 16, "bold"))
        title.pack(pady=10)

        frame = tk.Frame(self)
        frame.pack(pady=5)

        self.entries = {}
        for i, name in enumerate(BASE_FEATURES):
            tk.Label(frame, text=name, width=14, anchor="w").grid(row=i, column=0, padx=8, pady=6)
            e = tk.Entry(frame, width=20)
            e.grid(row=i, column=1, padx=8, pady=6)
            self.entries[name] = e

        # Pre-fill with an example
        defaults = {
            "engine-size": "130",
            "horsepower": "90",
            "curb-weight": "2400",
            "city-mpg": "28",
            "highway-mpg": "33",
        }
        for k, v in defaults.items():
            self.entries[k].insert(0, v)

        btn = tk.Button(self, text="Predict", command=self.on_predict, width=20)
        btn.pack(pady=10)

        self.result_label = tk.Label(self, text="Predicted Price: -", font=("Segoe UI", 14))
        self.result_label.pack(pady=5)

        tk.Label(self, text="Top contributors (approx):").pack(pady=(12, 2))
        self.contrib_text = tk.Text(self, height=8, width=62)
        self.contrib_text.pack(padx=10, pady=5)
        self.contrib_text.configure(state="disabled")

    def on_predict(self):
        try:
            base_vals = []
            for name in BASE_FEATURES:
                val = float(self.entries[name].get())
                base_vals.append(val)

            full_x = make_full_feature_row(base_vals)

            mean = self.model["mean"]
            std = self.model["std"]
            w = self.model["weights"]
            b = self.model["bias"]
            feature_names = self.model["all_features"]

            x_std = standardize(full_x, mean, std)
            contributions = [w[i] * x_std[i] for i in range(len(w))]
            pred = sum(contributions) + b

            ranked = sorted(
                zip(feature_names, contributions),
                key=lambda t: abs(t[1]),
                reverse=True
            )[:6]

            self.result_label.config(text=f"Predicted Price: {pred:.2f}")

            self.contrib_text.configure(state="normal")
            self.contrib_text.delete("1.0", tk.END)
            for fname, contrib in ranked:
                sign = "+" if contrib >= 0 else "-"
                self.contrib_text.insert(tk.END, f"{fname:18s} {sign}{abs(contrib):.2f}\n")
            self.contrib_text.configure(state="disabled")

        except Exception as e:
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    App().mainloop()