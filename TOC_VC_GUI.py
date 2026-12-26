import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import config

import joblib
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

DEFAULT_MODEL_PATH = config.resolve_model_path()

FEATURE_SPECS = [
    ("C", "Ring Count (C)", "counts", "11.13"),
    ("D", "Duration (D)", "\u03bcs", "239.32"),
    ("A", "Amplitude (A)", "dB", "54.64"),
    ("F", "Average Frequency (F)", "kHz", "163.66"),
    ("ASL", "Average Signal Level (ASL)", "dB", "38.32"),
    ("CP", "Counts to Peak (CP)", "counts", "3.05"),
    ("CF", "Center Frequency (CF)", "kHz", "282.69"),
    ("PF", "Peak Frequency (PF)", "kHz", "159.79"),
    ("B", "AE b-value (B, 3-s causal)", "-", "1.14"),
]

STAGE_META = {
    0: ("Stage I: Crack Closure", "#2E7D32", "#E8F5E9"),
    1: ("Stage II: Elastic Deformation", "#1565C0", "#E3F2FD"),
    2: ("Stage III: Stable Crack Growth", "#EF6C00", "#FFF3E0"),
    3: ("Stage IV: Unstable Crack Growth", "#C62828", "#FFEBEE"),
}

PRESETS = {
    "Stage I (Closure)": [18.23, 414.12, 56.03, 132.11, 45.53, 4.16, 254.06, 107.52, 0.92],
    "Stage II (Elastic)": [10.29, 228.82, 53.93, 150.83, 34.88, 3.40, 295.80, 173.72, 1.20],
    "Stage III (Stable)": [12.90, 285.85, 53.94, 200.93, 38.92, 3.08, 303.44, 194.63, 1.20],
    "Stage IV (Unstable)": [13.06, 724.47, 53.91, 90.09, 39.09, 7.50, 379.03, 240.45, 0.76],
}


class TOCVCBundlePredictor:
    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(str(model_path))
        obj = joblib.load(model_path)
        self.feature_names = [f[0] for f in FEATURE_SPECS]
        if isinstance(obj, dict):
            self.models = obj["models"]
            self.weights = obj["weights"]
            self.order = list(self.weights.keys())
            self.clf = None
        else:
            self.clf = obj
            self.models = {name: est for name, est in obj.estimators}
            raw_w = np.asarray(obj.weights, dtype=float)
            raw_w = raw_w / raw_w.sum()
            self.weights = {name: float(w) for (name, _), w in zip(obj.estimators, raw_w)}
            self.order = [name for name, _ in obj.estimators]

    def predict_proba_and_detail(self, X_df: pd.DataFrame):
        proba_ens = np.zeros((len(X_df), 4), dtype=float)
        base_preds = {}
        for name in self.order:
            w = float(self.weights[name])
            p = np.asarray(self.models[name].predict_proba(X_df), dtype=float)
            proba_ens += w * p
            base_preds[name] = (int(np.argmax(p[0])), float(np.max(p[0])), w)
        proba_ens /= np.clip(proba_ens.sum(axis=1, keepdims=True), 1e-12, None)
        return proba_ens, base_preds


class RockFractureGUI:
    def __init__(self, root: tk.Tk, model_path: Path = DEFAULT_MODEL_PATH):
        self.root = root
        self.root.title("TOC-VC Rock Fracture Stage Identification")
        self.root.geometry("1140x710")
        self.root.configure(bg="#F4F6F9")
        self.root.resizable(False, False)
        self.root.option_add("*Font", ("Times New Roman", 11))

        self.predictor = TOCVCBundlePredictor(model_path)
        self.entries = {}
        self.prob_bars = {}
        self.prob_labels = {}
        self.base_tree = None

        self._build_ui()
        self._load_preset("Stage IV (Unstable)")

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#1B365D", height=70)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header,
            text="TOC-VC Rock Fracture Stage Identification",
            font=("Times New Roman", 18, "bold"),
            fg="white",
            bg="#1B365D",
        ).pack(anchor="w", padx=22, pady=(10, 0))
        tk.Label(
            header,
            text="OOF-Weighted Soft-Voting Ensemble (9 AE Parameters, 0.1-s Window)",
            font=("Times New Roman", 11),
            fg="#CBD8E6",
            bg="#1B365D",
        ).pack(anchor="w", padx=22, pady=(0, 8))

        body = tk.Frame(self.root, bg="#F4F6F9")
        body.pack(fill="both", expand=True, padx=18, pady=14)

        left = tk.LabelFrame(
            body,
            text="  Input AE Parameters (0.1-s Window Mean; Causal 3-s b-value)  ",
            font=("Times New Roman", 12, "bold"),
            fg="#1B365D",
            bg="white",
            bd=1,
            relief="solid",
            padx=14,
            pady=10,
        )
        left.pack(side="left", fill="both", expand=False, padx=(0, 12))
        left.configure(width=470)

        for code, desc, unit, default_val in FEATURE_SPECS:
            row = tk.Frame(left, bg="white")
            row.pack(fill="x", pady=4)
            tk.Label(
                row,
                text=f"{desc}:",
                font=("Times New Roman", 11),
                fg="#222222",
                bg="white",
                width=27,
                anchor="w",
            ).pack(side="left")
            ent = tk.Entry(
                row,
                font=("Times New Roman", 11),
                width=12,
                justify="right",
                bd=1,
                relief="solid",
                bg="#FAFCFF",
            )
            ent.insert(0, default_val)
            ent.pack(side="left", padx=(4, 6))
            tk.Label(
                row,
                text=unit,
                font=("Times New Roman", 11),
                fg="#666666",
                bg="white",
                width=7,
                anchor="w",
            ).pack(side="left")
            self.entries[code] = ent

        preset_frame = tk.LabelFrame(
            left,
            text=" Example Presets ",
            font=("Times New Roman", 10, "bold"),
            fg="#444444",
            bg="white",
            padx=6,
            pady=6,
        )
        preset_frame.pack(fill="x", pady=(12, 8))
        for i, pname in enumerate(PRESETS.keys()):
            btn = tk.Button(
                preset_frame,
                text=pname,
                font=("Times New Roman", 10),
                bg="#EEF3F8",
                fg="#1B365D",
                activebackground="#D9E6F2",
                relief="groove",
                padx=6,
                pady=3,
                command=lambda n=pname: self._load_preset(n),
            )
            btn.grid(row=i // 2, column=i % 2, sticky="ew", padx=4, pady=3)
        preset_frame.grid_columnconfigure(0, weight=1)
        preset_frame.grid_columnconfigure(1, weight=1)

        btn_row = tk.Frame(left, bg="white")
        btn_row.pack(fill="x", pady=(8, 2))
        tk.Button(
            btn_row,
            text="Identify Stage",
            font=("Times New Roman", 11, "bold"),
            bg="#1B6EC2",
            fg="white",
            activebackground="#155799",
            relief="flat",
            padx=12,
            pady=7,
            command=self.run_single_prediction,
        ).pack(side="left", expand=True, fill="x", padx=(0, 6))

        tk.Button(
            btn_row,
            text="Batch Predict (CSV/Excel)",
            font=("Times New Roman", 11),
            bg="#2E7D32",
            fg="white",
            activebackground="#1B5E20",
            relief="flat",
            padx=10,
            pady=7,
            command=self.run_batch_prediction,
        ).pack(side="left", expand=True, fill="x", padx=(0, 6))

        tk.Button(
            btn_row,
            text="Clear",
            font=("Times New Roman", 11),
            bg="#E0E4E8",
            fg="#333333",
            relief="flat",
            padx=10,
            pady=7,
            command=self.clear_inputs,
        ).pack(side="left")

        right = tk.Frame(body, bg="#F4F6F9")
        right.pack(side="left", fill="both", expand=True)

        verdict_card = tk.LabelFrame(
            right,
            text="  Identified Fracture Stage (OOF-Weighted Soft Voting)  ",
            font=("Times New Roman", 12, "bold"),
            fg="#1B365D",
            bg="white",
            bd=1,
            relief="solid",
            padx=14,
            pady=10,
        )
        verdict_card.pack(fill="x", pady=(0, 10))

        self.stage_banner = tk.Label(
            verdict_card,
            text="Stage IV: Unstable Crack Growth",
            font=("Times New Roman", 16, "bold"),
            fg="#C62828",
            bg="#FFEBEE",
            pady=10,
            bd=1,
            relief="solid",
        )
        self.stage_banner.pack(fill="x", pady=(2, 8))

        meta_row = tk.Frame(verdict_card, bg="white")
        meta_row.pack(fill="x")
        self.conf_label = tk.Label(
            meta_row,
            text="Ensemble Confidence: --",
            font=("Times New Roman", 11, "bold"),
            fg="#222222",
            bg="white",
        )
        self.conf_label.pack(side="left")
        self.latency_label = tk.Label(
            meta_row,
            text="Inference Latency: -- ms",
            font=("Times New Roman", 11),
            fg="#555555",
            bg="white",
        )
        self.latency_label.pack(side="right")

        prob_card = tk.LabelFrame(
            right,
            text="  Posterior Class Probability Distribution  ",
            font=("Times New Roman", 12, "bold"),
            fg="#1B365D",
            bg="white",
            bd=1,
            relief="solid",
            padx=14,
            pady=10,
        )
        prob_card.pack(fill="x", pady=(0, 10))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNR.Treeview", font=("Times New Roman", 11), rowheight=26)
        style.configure("TNR.Treeview.Heading", font=("Times New Roman", 11, "bold"))
        for cls_idx, (sname, fg_hex, _bg) in STAGE_META.items():
            s_name = f"Stage{cls_idx}.Horizontal.TProgressbar"
            style.configure(s_name, troughcolor="#ECEFF1", background=fg_hex, thickness=14)
            prow = tk.Frame(prob_card, bg="white")
            prow.pack(fill="x", pady=4)
            tk.Label(
                prow,
                text=sname,
                font=("Times New Roman", 11),
                fg="#222222",
                bg="white",
                width=29,
                anchor="w",
            ).pack(side="left")
            bar = ttk.Progressbar(prow, style=s_name, maximum=100.0, length=180)
            bar.pack(side="left", padx=(4, 8), fill="x", expand=True)
            plab = tk.Label(
                prow,
                text="0.0%",
                font=("Times New Roman", 11, "bold"),
                fg=fg_hex,
                bg="white",
                width=7,
                anchor="e",
            )
            plab.pack(side="right")
            self.prob_bars[cls_idx] = bar
            self.prob_labels[cls_idx] = plab

        base_card = tk.LabelFrame(
            right,
            text="  Base Learners (OOF Weights)  ",
            font=("Times New Roman", 12, "bold"),
            fg="#1B365D",
            bg="white",
            bd=1,
            relief="solid",
            padx=10,
            pady=8,
        )
        base_card.pack(fill="both", expand=True)

        cols = ("model", "weight", "pred", "conf")
        self.base_tree = ttk.Treeview(
            base_card, columns=cols, show="headings", height=5, style="TNR.Treeview"
        )
        self.base_tree.heading("model", text="Base Learner")
        self.base_tree.heading("weight", text="OOF Weight")
        self.base_tree.heading("pred", text="Predicted Stage")
        self.base_tree.heading("conf", text="Top Prob.")
        self.base_tree.column("model", width=125, anchor="w")
        self.base_tree.column("weight", width=95, anchor="center")
        self.base_tree.column("pred", width=235, anchor="w")
        self.base_tree.column("conf", width=85, anchor="e")
        self.base_tree.pack(fill="both", expand=True)

        footer = tk.Frame(self.root, bg="#E8EDF2", height=32)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        tk.Label(
            footer,
            text="Trained on laboratory UCS AE windows (granite, sandstone, marble; 45 dB threshold).",
            font=("Times New Roman", 10, "italic"),
            fg="#455A64",
            bg="#E8EDF2",
        ).pack(side="left", padx=18, pady=5)

    def _load_preset(self, name: str):
        vals = PRESETS[name]
        for (code, *_), v in zip(FEATURE_SPECS, vals):
            self.entries[code].delete(0, tk.END)
            self.entries[code].insert(0, f"{v:.2f}")
        self.run_single_prediction()

    def clear_inputs(self):
        for ent in self.entries.values():
            ent.delete(0, tk.END)

    def run_single_prediction(self):
        try:
            vals = [float(self.entries[code].get().strip()) for code, *_ in FEATURE_SPECS]
        except ValueError:
            messagebox.showerror("Input Error", "Enter valid numerical values for all 9 AE features.")
            return

        X_df = pd.DataFrame([vals], columns=[f[0] for f in FEATURE_SPECS])
        t0 = time.perf_counter()
        proba, base_preds = self.predictor.predict_proba_and_detail(X_df)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        p = proba[0]
        pred_cls = int(np.argmax(p))
        sname, fg_hex, bg_hex = STAGE_META[pred_cls]
        self.stage_banner.configure(text=sname, fg=fg_hex, bg=bg_hex)
        self.conf_label.configure(text=f"Ensemble Confidence: {p[pred_cls] * 100:.2f}%")
        self.latency_label.configure(text=f"Single-Window Latency: {dt_ms:.1f} ms")

        for cls_idx in range(4):
            pct = float(p[cls_idx]) * 100.0
            self.prob_bars[cls_idx]["value"] = pct
            self.prob_labels[cls_idx].configure(text=f"{pct:5.1f}%")

        for item in self.base_tree.get_children():
            self.base_tree.delete(item)
        for mname, (bcls, bconf, bw) in base_preds.items():
            self.base_tree.insert(
                "",
                "end",
                values=(mname, f"{bw:.4f}", STAGE_META[bcls][0], f"{bconf * 100:.1f}%"),
            )

    def run_batch_prediction(self):
        fpath = filedialog.askopenfilename(
            title="Select AE Feature Table (CSV or Excel)",
            filetypes=[("Excel/CSV files", "*.xlsx *.xls *.csv")],
        )
        if not fpath:
            return
        try:
            df = pd.read_csv(fpath) if fpath.lower().endswith(".csv") else pd.read_excel(fpath)
            req = [f[0] for f in FEATURE_SPECS]
            missing = [c for c in req if c not in df.columns]
            if missing:
                messagebox.showerror("Missing Columns", f"Missing columns: {missing}")
                return
            t0 = time.perf_counter()
            proba, _ = self.predictor.predict_proba_and_detail(df[req].astype(float))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            out = df.copy()
            out["Pred_Stage_1to4"] = np.argmax(proba, axis=1) + 1
            for k in range(4):
                out[f"Prob_Stage_{k + 1}"] = np.round(proba[:, k], 4)
            save_path = filedialog.asksaveasfilename(
                title="Save Batch Predictions",
                defaultextension=".xlsx",
                filetypes=[("Excel Workbook", "*.xlsx"), ("CSV File", "*.csv")],
            )
            if save_path:
                if save_path.lower().endswith(".csv"):
                    out.to_csv(save_path, index=False)
                else:
                    out.to_excel(save_path, index=False)
                messagebox.showinfo(
                    "Batch Complete",
                    f"Processed {len(df)} windows in {dt_ms:.1f} ms.\nSaved to:\n{save_path}",
                )
        except Exception as exc:
            messagebox.showerror("Batch Error", str(exc))


def main():
    root = tk.Tk()
    RockFractureGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
