import os
import math
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except ImportError:
    CatBoostClassifier = None
    HAS_CAT = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    XGBClassifier = None
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    LGBMClassifier = None
    HAS_LGBM = False

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    optuna = None
    HAS_OPTUNA = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
OPENING_DIR = DATA_DIR / "opening"
MODELS_DIR = SCRIPT_DIR / "models"
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_9_PATH = DATA_DIR / "intact_9features.xlsx"
DATA_12_PATH = DATA_DIR / "intact_12features.xlsx"
RAW_EVENTS_PATH = DATA_DIR / "intact_raw_events.npz"

FEATS_9 = ["C", "D", "A", "F", "ASL", "CP", "CF", "PF", "B"]
FEATS_12 = ["R", "C", "E", "D", "A", "F", "ASL", "CP", "S", "CF", "PF", "B"]
STAGE_LABELS = ["Stage I", "Stage II", "Stage III", "Stage IV"]

SPECIMEN_SLICES = {
    "G1": (0, 1054),
    "S1": (1054, 1833),
    "M1": (1833, 2496),
}

LOCKED_PARAMS = {
    "DT": {"max_depth": 100, "min_samples_split": 10},
    "RF": {
        "n_estimators": 350,
        "max_depth": 61,
        "min_samples_split": 34,
        "min_samples_leaf": 3,
    },
    "XGBoost": {
        "n_estimators": 407,
        "learning_rate": 0.0916856293,
        "max_depth": 26,
    },
    "LightGBM": {
        "n_estimators": 314,
        "learning_rate": 0.0787218284,
        "max_depth": 19,
        "num_leaves": 95,
    },
    "CatBoost": {
        "iterations": 246,
        "learning_rate": 0.0591848924,
        "depth": 9,
        "l2_leaf_reg": 2.0919869,
    },
    "GBDT": {
        "n_estimators": 332,
        "learning_rate": 0.0691982262,
        "max_depth": 43,
        "min_samples_split": 19,
    },
    "AdaBoost": {
        "n_estimators": 300,
        "learning_rate": 0.1,
    },
    "KNN": {
        "n_neighbors": 32,
        "weights": "distance",
    },
    "BPNN": {
        "hidden_layer_sizes": (88,),
        "solver": "lbfgs",
        "max_iter": 1000,
    },
    "SVM": {
        "C": 0.807916548,
        "gamma": 0.0001,
        "kernel": "rbf",
    },
}

BASE_SEED = 115
REPEATED_SEEDS = [42, 100, 115, 202, 303, 404, 505, 606, 707, 808]

OPENING_SPECS = [
    {
        "idx": 1, "code": "G-C", "rock": "Granite", "shape": "Circular",
        "x_max": 520, "ref_lines": [68, 240, 418],
        "peak_stress_mpa": 101.5852, "peak_time_s": 508.1,
        "visible_fail_s": 376.20, "ejection_s": 376.20, "slab_spall_s": 417.00,
    },
    {
        "idx": 2, "code": "S-C", "rock": "Sandstone", "shape": "Circular",
        "x_max": 360, "ref_lines": [44, 166, 261],
        "peak_stress_mpa": 70.6652, "peak_time_s": 351.5,
        "visible_fail_s": 301.30, "ejection_s": 301.30, "slab_spall_s": 315.10,
    },
    {
        "idx": 3, "code": "G-R", "rock": "Granite", "shape": "Rectangular",
        "x_max": 500, "ref_lines": [66, 246, 394],
        "peak_stress_mpa": 95.6621, "peak_time_s": 478.4,
        "visible_fail_s": 461.30, "ejection_s": 461.30, "slab_spall_s": 468.70,
    },
    {
        "idx": 4, "code": "S-R", "rock": "Sandstone", "shape": "Rectangular",
        "x_max": 340, "ref_lines": [50, 178, 233],
        "peak_stress_mpa": 61.5362, "peak_time_s": 307.8,
        "visible_fail_s": 249.00, "ejection_s": 249.00, "slab_spall_s": 269.90,
    },
    {
        "idx": 5, "code": "G-D", "rock": "Granite", "shape": "D-shaped",
        "x_max": 450, "ref_lines": [63, 178, 360],
        "peak_stress_mpa": 86.5191, "peak_time_s": 432.5,
        "visible_fail_s": 376.24, "ejection_s": 376.20, "slab_spall_s": 400.10,
    },
    {
        "idx": 6, "code": "S-D", "rock": "Sandstone", "shape": "D-shaped",
        "x_max": 350, "ref_lines": [58, 178, 283],
        "peak_stress_mpa": 65.5102, "peak_time_s": 327.6,
        "visible_fail_s": 309.85, "ejection_s": 319.70, "slab_spall_s": 322.88,
    },
]


def resolve_model_path() -> Path:
    p = RESULTS_DIR / "main3_ensemble_stats" / "TOC_VC_OOF.pkl"
    if p.exists():
        return p
    return MODELS_DIR / "TOC_VC_OOF.pkl"


def resolve_params_path() -> Path:
    p = RESULTS_DIR / "main2_scaling_bounds" / "updated_all10_params.json"
    if p.exists():
        return p
    return MODELS_DIR / "updated_all10_params.json"


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def save_figure(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def load_database(n_features: int = 9, align_clean_b: bool = True):
    path = DATA_9_PATH if n_features == 9 else DATA_12_PATH
    df = pd.read_excel(path, sheet_name="database").copy()
    assert len(df) == 2496

    raw_stage = df["Stage"]
    assert raw_stage.notna().all()
    assert np.allclose(raw_stage.values, np.round(raw_stage.values))
    y = raw_stage.round().astype(int).values
    assert set(np.unique(y)) == {0, 1, 2, 3}
    assert y[1053] == 3 and y[1054] == 0
    assert y[1832] == 3 and y[1833] == 0

    if n_features == 12 and align_clean_b:
        df9 = pd.read_excel(DATA_9_PATH, sheet_name="database")
        assert len(df9) == len(df)
        for col in ["C", "D", "A", "F", "ASL", "CP", "CF", "PF"]:
            assert np.allclose(df[col].values, df9[col].values, rtol=1e-6, atol=1e-6)
        df["B"] = df9["B"].values

    if "Specimen" not in df.columns:
        spec = np.empty(len(df), dtype=object)
        for name, (a, b) in SPECIMEN_SLICES.items():
            spec[a:b] = name
        df["Specimen"] = spec
    else:
        spec = df["Specimen"].astype(object).values

    assert "Time_s" in df.columns and np.isfinite(df["Time_s"].values).all()
    feat_cols = FEATS_9 if n_features == 9 else FEATS_12
    X = df[feat_cols].copy()
    assert X.notna().all().all()
    return df, X, y, spec


def split_train_test(n_samples: int):
    idx = np.arange(n_samples)
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=BASE_SEED)
    return tr_idx, te_idx


def _pin_threads(n=1):
    for var in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[var] = str(n)


class RavelPredict(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator = clone(self.estimator)
        self.estimator.fit(X, y)
        self.classes_ = (
            np.asarray(self.estimator.classes_)
            if hasattr(self.estimator, "classes_")
            else np.unique(y)
        )
        return self

    def predict(self, X):
        return np.asarray(self.estimator.predict(X)).ravel()

    def predict_proba(self, X):
        return np.asarray(self.estimator.predict_proba(X), dtype=float)


class PrefitSoftVotingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, estimators, weights=None, threads=None):
        self.estimators = estimators
        self.weights = weights
        self.threads = threads
        self.classes_ = None

    def fit(self, X=None, y=None):
        ref_classes = None
        for name, est in self.estimators:
            if hasattr(est, "classes_"):
                c = np.asarray(est.classes_)
                if ref_classes is None:
                    ref_classes = c
                else:
                    assert set(c.tolist()) == set(ref_classes.tolist())
        if ref_classes is None:
            if y is None:
                raise ValueError("Cannot infer classes_")
            ref_classes = np.unique(y)
        self.classes_ = np.sort(ref_classes)

        if self.weights is not None:
            w = np.asarray(self.weights, dtype=float)
            assert len(w) == len(self.estimators)
            assert np.all(np.isfinite(w)) and np.all(w >= 0) and w.sum() > 0
        return self

    def predict_proba(self, X):
        if self.threads is not None:
            _pin_threads(self.threads)
        aligned = []
        for name, est in self.estimators:
            p = np.asarray(est.predict_proba(X), dtype=float)
            assert np.isfinite(p).all()
            src_classes = (
                np.asarray(est.classes_) if hasattr(est, "classes_") else self.classes_
            )
            M = np.zeros((p.shape[0], len(self.classes_)), dtype=float)
            for j, c in enumerate(src_classes):
                idx = np.where(self.classes_ == c)[0]
                assert idx.size == 1
                M[:, idx[0]] = p[:, j]
            aligned.append(M)
        P = np.stack(aligned, axis=0)
        if self.weights is None:
            w = np.ones(P.shape[0], dtype=float) / P.shape[0]
        else:
            w = np.asarray(self.weights, dtype=float)
            w = w / w.sum()
        avg_proba = np.tensordot(w, P, axes=(0, 0))
        assert np.allclose(avg_proba.sum(axis=1), 1.0, atol=1e-4)
        return avg_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def build_base_model(
    name: str,
    seed: int = BASE_SEED,
    use_scaler: bool = True,
    override_params: dict = None,
    n_jobs: int = 1,
):
    p = dict(LOCKED_PARAMS[name])
    if override_params:
        p.update(override_params)

    if name == "DT":
        return DecisionTreeClassifier(
            max_depth=int(p["max_depth"]) if p["max_depth"] is not None else None,
            min_samples_split=int(p["min_samples_split"]),
            min_samples_leaf=int(p.get("min_samples_leaf", 1)),
            random_state=seed,
        )
    if name == "RF":
        return RandomForestClassifier(
            n_estimators=int(p["n_estimators"]),
            max_depth=int(p["max_depth"]) if p["max_depth"] is not None else None,
            min_samples_split=int(p["min_samples_split"]),
            min_samples_leaf=int(p["min_samples_leaf"]),
            max_features=p.get("max_features", "sqrt"),
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "XGBoost":
        if not HAS_XGB:
            raise ImportError("xgboost is required")
        return XGBClassifier(
            n_estimators=int(p["n_estimators"]),
            learning_rate=float(p["learning_rate"]),
            max_depth=int(p["max_depth"]),
            min_child_weight=float(p.get("min_child_weight", 1.0)),
            subsample=float(p.get("subsample", 1.0)),
            colsample_bytree=float(p.get("colsample_bytree", 1.0)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            random_state=seed,
            eval_metric="mlogloss",
            verbosity=0,
            n_jobs=n_jobs,
        )
    if name == "LightGBM":
        if not HAS_LGBM:
            raise ImportError("lightgbm is required")
        sub = float(p.get("subsample", 1.0))
        return LGBMClassifier(
            n_estimators=int(p["n_estimators"]),
            learning_rate=float(p["learning_rate"]),
            max_depth=int(p["max_depth"]),
            num_leaves=int(p["num_leaves"]),
            min_child_samples=int(p.get("min_child_samples", 20)),
            subsample=sub,
            subsample_freq=1 if sub < 1.0 else 0,
            reg_lambda=float(p.get("reg_lambda", 0.0)),
            random_state=seed,
            verbose=-1,
            n_jobs=n_jobs,
        )
    if name == "CatBoost":
        if not HAS_CAT:
            raise ImportError("catboost is required")
        return CatBoostClassifier(
            iterations=int(p["iterations"]),
            learning_rate=float(p["learning_rate"]),
            depth=int(p["depth"]),
            l2_leaf_reg=float(p["l2_leaf_reg"]),
            random_seed=seed,
            thread_count=n_jobs if n_jobs > 0 else -1,
            verbose=0,
            allow_writing_files=False,
        )
    if name == "GBDT":
        return GradientBoostingClassifier(
            n_estimators=int(p["n_estimators"]),
            learning_rate=float(p["learning_rate"]),
            max_depth=int(p["max_depth"]),
            min_samples_split=int(p["min_samples_split"]),
            min_samples_leaf=int(p.get("min_samples_leaf", 1)),
            subsample=float(p.get("subsample", 1.0)),
            max_features=p.get("max_features", None),
            random_state=seed,
        )
    if name == "AdaBoost":
        return AdaBoostClassifier(
            n_estimators=int(p["n_estimators"]),
            learning_rate=float(p["learning_rate"]),
            random_state=seed,
        )
    if name == "KNN":
        clf = KNeighborsClassifier(
            n_neighbors=int(p["n_neighbors"]),
            weights=p["weights"],
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if use_scaler else clf
    if name == "BPNN":
        clf = MLPClassifier(
            hidden_layer_sizes=p["hidden_layer_sizes"],
            solver=p["solver"],
            max_iter=int(p.get("max_iter", 1000)),
            alpha=float(p.get("alpha", 0.0001)),
            random_state=seed,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if use_scaler else clf
    if name == "SVM":
        clf = SVC(
            C=float(p["C"]),
            gamma=p["gamma"],
            kernel=p.get("kernel", "rbf"),
            probability=True,
            random_state=seed,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if use_scaler else clf

    raise ValueError(f"Unknown model: {name}")


def compute_multiclass_metrics(y_true, y_pred, y_proba=None):
    out = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision_Macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Recall_Macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1_Macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_proba is not None:
        out["AUC_Macro_OvR"] = float(
            roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        )
    return out


def run_toc_optimizer(
    fobj,
    lb,
    ub,
    n_pop: int = 10,
    max_evals: int = 60,
    seed: int = 42,
):
    rng = np.random.RandomState(seed)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    dim = len(lb)

    nto = 4
    nt = 3
    To = nto - nt
    nw = max(1, n_pop - nto)

    eval_count = 0
    best_cost = np.inf
    best_pos = None
    best_nfe = 0
    history = []

    def safe_eval(x):
        nonlocal eval_count, best_cost, best_pos, best_nfe
        x_clip = np.clip(x, lb, ub)
        val = float(fobj(x_clip))
        eval_count += 1
        if val < best_cost:
            best_cost = val
            best_pos = x_clip.copy()
            best_nfe = eval_count
        history.append(best_cost)
        return val

    pop = rng.rand(n_pop, dim) * (ub - lb) + lb
    fit = np.full(n_pop, np.inf)
    for i in range(n_pop):
        if eval_count >= max_evals:
            break
        fit[i] = safe_eval(pop[i])

    order = np.argsort(fit)
    pop = pop[order]
    fit = fit[order]

    Tornado_position = pop[:To].copy()
    Tornado_cost = fit[:To].copy()
    Windstorm_position = pop[nto : nto + nw].copy()
    Windstorm_cost = fit[nto : nto + nw].copy()
    best_Windstorm_position = Windstorm_position.copy()
    best_Windstorm_cost = Windstorm_cost.copy()

    vel_storm = 0.1 * Windstorm_position.copy()

    nwindstorms = rng.permutation(nw)
    nwindstorms = np.sort(nwindstorms[: min(nto, nw)])
    nWT = np.diff(nwindstorms)
    nWT = np.append(nWT, nw - int(np.sum(nWT)))
    nWT1 = max(1, int(nWT[0])) if len(nWT) > 0 else max(1, nw // 2)

    max_it = max(1, math.ceil((max_evals - n_pop) / nWT1) + 2)

    b_r = 100000.0
    fdelta = np.array([-1.0, 1.0])
    chi = 4.10
    eta = 2.0 / abs(2.0 - chi - math.sqrt(chi**2 - 4.0 * chi))
    omega = 7.292115e-5

    t = 0
    while eval_count < max_evals and t < max_it:
        mu = 0.5 + rng.rand() / 2.0
        ay = (max_it - (t**2 / max_it)) / max_it
        Rl = 2.0 / (1.0 + math.exp((-t + max_it / 2.0) / 2.0))
        Rr = -2.0 / (1.0 + math.exp((-t + max_it / 2.0) / 2.0))

        for i in range(nw):
            for j in range(dim):
                if rng.rand() > 0.5:
                    delta1 = fdelta[rng.randint(0, 2)]
                    zeta = rng.randint(0, To)
                    rr = 1.0 + rng.rand() * 3.0
                    wr = (2.0 * rng.rand() - (rng.rand() + rng.rand())) / rr
                    c = b_r * delta1 * wr
                    f_cor = 2.0 * omega * math.sin(-1.0 + 2.0 * rng.rand())
                    phi_ij = Tornado_position[zeta, j] - Windstorm_position[i, j]
                    if Rl >= 0 and phi_ij >= 0:
                        phi_ij = -phi_ij
                    CF = abs(((f_cor**2 * Rl**2) / 4.0) - Rl * phi_ij)
                    vel_storm[i, j] = eta * (
                        mu * vel_storm[i, j] - c * (f_cor * Rl) / 2.0 + math.sqrt(CF)
                    )
                else:
                    delta1 = fdelta[rng.randint(0, 2)]
                    zeta = rng.randint(0, To)
                    rr = 1.0 + rng.rand() * 3.0
                    wr = (2.0 * rng.rand() - (rng.rand() + rng.rand())) / rr
                    c = b_r * delta1 * wr
                    phi_ij = Tornado_position[zeta, j] - Windstorm_position[i, j]
                    if Rr <= 0 and phi_ij <= 0:
                        phi_ij = -phi_ij
                    f_cor = 2.0 * omega * math.sin(-1.0 + 2.0 * rng.rand())
                    CF = abs(((f_cor**2 * Rr**2) / 4.0) - Rr * phi_ij)
                    vel_storm[i, j] = eta * (
                        mu * vel_storm[i, j] - c * (f_cor * Rr) / 2.0 + math.sqrt(CF)
                    )

        for i in range(nWT1):
            if eval_count >= max_evals:
                break
            rand_idx = rng.randint(0, nWT1)
            alpha = abs(2.0 * ay * rng.rand() - ay)
            new_pos = (
                Windstorm_position[i]
                + 2.0 * alpha * (Tornado_position[0] - Windstorm_position[rand_idx])
                + vel_storm[i]
            )
            Windstorm_position[i] = np.clip(new_pos, lb, ub)
            Windstorm_cost[i] = safe_eval(Windstorm_position[i])
            if Windstorm_cost[i] < best_Windstorm_cost[i]:
                best_Windstorm_position[i] = Windstorm_position[i].copy()
                best_Windstorm_cost[i] = Windstorm_cost[i]

        min_idx = int(np.argmin(best_Windstorm_cost[:nWT1]))
        if best_Windstorm_cost[min_idx] < Tornado_cost[0]:
            Tornado_cost[0] = best_Windstorm_cost[min_idx]
            Tornado_position[0] = best_Windstorm_position[min_idx].copy()

        t += 1

    return best_cost, best_pos, np.asarray(history, dtype=float), best_nfe
