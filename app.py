import json
import tkinter as tk
from tkinter import messagebox
from pathlib import Path

from source.features import BASE_FEATURES, make_full_feature_row

MODEL_PATH = Path("models/linear_regression_model.json")


BG = "#0b1220"
PANEL = "#111a2e"
FG = "#e8eefc"
MUTED = "#a7b4d6"
ACCENT = "#60a5fa"
BTN_BG = "#2563eb"
BTN_BG_HOVER = "#1d4ed8"
BTN2_BG = "#24314f"
BTN2_HOVER = "#1e293b"
TEXT_BG = "#0a1020"
BORDER = "#23304f"
ERROR = "#ef4444"
POS = "#22c55e"
NEG = "#f97316"


def standardize(x, mean, std):
    return [(x[i] - mean[i]) / std[i] for i in range(len(x))]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train first: python -m source.train")
    return json.load(MODEL_PATH.open("r", encoding="utf-8"))


class PlaceholderEntry(tk.Entry):
    """Entry with placeholder text (shows until user types)."""
    def __init__(self, master, placeholder="", *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.placeholder = placeholder
        self.placeholder_color = MUTED
        self.normal_color = FG
        self.is_placeholder = True

        self.bind("<FocusIn>", self._clear_placeholder)
        self.bind("<FocusOut>", self._show_placeholder)

        self._show_placeholder()

    def _show_placeholder(self, event=None):
        if not self.get().strip():
            self.is_placeholder = True
            self.configure(fg=self.placeholder_color)
            self.delete(0, tk.END)
            self.insert(0, self.placeholder)

    def _clear_placeholder(self, event=None):
        if self.is_placeholder:
            self.is_placeholder = False
            self.configure(fg=self.normal_color)
            self.delete(0, tk.END)

    def get_value(self) -> str:
        if self.is_placeholder:
            return ""
        return self.get().strip()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Car Price Predictor")
        self.geometry("860x560")
        self.configure(bg=BG)

        try:
            self.model = load_model()
        except Exception as e:
            messagebox.showerror("Error", str(e))
            raise

        self._build_ui()

    def _build_ui(self):
        # Header
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=16, pady=(16, 8))

        tk.Label(
            header, text="Car Price Prediction",
            font=("Segoe UI", 20, "bold"),
            fg=FG, bg=BG
        ).pack(anchor="w")

        tk.Label(
            header, text="Enter values → Predict. (No auto-fill)",
            font=("Segoe UI", 10),
            fg=MUTED, bg=BG
        ).pack(anchor="w", pady=(2, 0))

        # Main body (2 columns)
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=12)

        left = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        right = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        right.pack(side="left", fill="both", expand=True)

        # LEFT: Inputs
        tk.Label(left, text="Inputs", font=("Segoe UI", 14, "bold"), fg=FG, bg=PANEL).pack(
            anchor="w", padx=12, pady=(12, 8)
        )

        grid = tk.Frame(left, bg=PANEL)
        grid.pack(fill="x", padx=12)

        # Placeholders per feature
        placeholders = {
            "engine-size": "e.g. 130",
            "horsepower": "e.g. 90",
            "curb-weight": "e.g. 2400",
            "city-mpg": "e.g. 28",
            "highway-mpg": "e.g. 33",
        }

        self.entries = {}
        for r, name in enumerate(BASE_FEATURES):
            tk.Label(
                grid, text=name, font=("Segoe UI", 10, "bold"),
                fg=FG, bg=PANEL
            ).grid(row=r, column=0, sticky="w", pady=8)

            ent = PlaceholderEntry(
                grid,
                placeholder=placeholders.get(name, ""),
                width=26,
                bg=TEXT_BG, fg=FG, insertbackground=FG,
                relief="flat",
                highlightbackground=BORDER, highlightthickness=1
            )
            ent.grid(row=r, column=1, sticky="w", padx=(12, 0), pady=8)
            self.entries[name] = ent

        # Buttons
        btn_row = tk.Frame(left, bg=PANEL)
        btn_row.pack(fill="x", padx=12, pady=12)

        self.predict_btn = tk.Button(
            btn_row, text="Predict", command=self.on_predict,
            bg=BTN_BG, fg="white",
            activebackground=BTN_BG_HOVER, activeforeground="white",
            relief="flat", padx=18, pady=10
        )
        self.predict_btn.pack(side="left")

        self.predict_btn.bind("<Enter>", lambda e: self.predict_btn.configure(bg=BTN_BG_HOVER))
        self.predict_btn.bind("<Leave>", lambda e: self.predict_btn.configure(bg=BTN_BG))

        clear_btn = tk.Button(
            btn_row, text="Clear", command=self.on_clear,
            bg=BTN2_BG, fg=FG,
            activebackground=BTN2_HOVER, activeforeground=FG,
            relief="flat", padx=18, pady=10
        )
        clear_btn.pack(side="left", padx=(10, 0))

        example_btn = tk.Button(
            btn_row, text="Fill Example", command=self.on_fill_example,
            bg=BTN2_BG, fg=FG,
            activebackground=BTN2_HOVER, activeforeground=FG,
            relief="flat", padx=18, pady=10
        )
        example_btn.pack(side="left", padx=(10, 0))

        self.status = tk.Label(left, text="Status: ready", fg=MUTED, bg=PANEL, font=("Segoe UI", 10))
        self.status.pack(anchor="w", padx=12, pady=(0, 12))

        # RIGHT: Results
        tk.Label(right, text="Result", font=("Segoe UI", 14, "bold"), fg=FG, bg=PANEL).pack(
            anchor="w", padx=12, pady=(12, 8)
        )

        self.result_label = tk.Label(
            right, text="Predicted Price: -",
            font=("Segoe UI", 18, "bold"),
            fg=ACCENT, bg=PANEL
        )
        self.result_label.pack(anchor="w", padx=12, pady=(4, 10))

        tk.Label(
            right, text="Top contributors (approx):",
            font=("Segoe UI", 10),
            fg=MUTED, bg=PANEL
        ).pack(anchor="w", padx=12)

        # Text area with tags for color
        self.contrib = tk.Text(
            right, height=16,
            bg=TEXT_BG, fg=FG, insertbackground=FG,
            relief="flat",
            highlightbackground=BORDER, highlightthickness=1
        )
        self.contrib.pack(fill="both", expand=True, padx=12, pady=(8, 12))
        self.contrib.tag_configure("pos", foreground=POS)
        self.contrib.tag_configure("neg", foreground=NEG)
        self.contrib.tag_configure("name", foreground=FG)

        self.contrib.configure(state="disabled")

    def _read_inputs(self):
        vals = []
        for name in BASE_FEATURES:
            raw = self.entries[name].get_value()
            if raw == "":
                raise ValueError(f"Missing value for: {name}")

            try:
                v = float(raw)
            except ValueError:
                raise ValueError(f"Invalid number for {name}: '{raw}'")

            vals.append(v)
        return vals

    def on_fill_example(self):
        # This does NOT auto-fill on startup; only when user clicks.
        example = {
            "engine-size": "130",
            "horsepower": "90",
            "curb-weight": "2400",
            "city-mpg": "28",
            "highway-mpg": "33",
        }
        for k, v in example.items():
            e = self.entries[k]
            e._clear_placeholder()
            e.delete(0, tk.END)
            e.insert(0, v)
        self.status.config(text="Status: example filled")

    def on_clear(self):
        for name in BASE_FEATURES:
            e = self.entries[name]
            e.delete(0, tk.END)
            e._show_placeholder()
        self.result_label.config(text="Predicted Price: -", fg=ACCENT)
        self._set_contrib_lines([])
        self.status.config(text="Status: cleared")

    def _set_contrib_lines(self, lines):
        self.contrib.configure(state="normal")
        self.contrib.delete("1.0", tk.END)
        for (fname, contrib) in lines:
            tag = "pos" if contrib >= 0 else "neg"
            sign = "+" if contrib >= 0 else "-"
            self.contrib.insert(tk.END, f"{fname:18s} ", ("name",))
            self.contrib.insert(tk.END, f"{sign}{abs(contrib):.2f}\n", (tag,))
        self.contrib.configure(state="disabled")

    def on_predict(self):
        try:
            self.status.config(text="Status: predicting...")
            base_vals = self._read_inputs()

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
            )[:10]

            self.result_label.config(text=f"Predicted Price: {pred:.2f}", fg=ACCENT)
            self._set_contrib_lines(ranked)
            self.status.config(text="Status: done")

        except Exception as e:
            self.status.config(text="Status: error")
            self.result_label.config(fg=ERROR)
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    App().mainloop()