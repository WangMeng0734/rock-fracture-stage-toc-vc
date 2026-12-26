import config
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_score
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from config import (
    RESULTS_DIR,
    BASE_SEED,
    REPEATED_SEEDS,
    LOCKED_PARAMS,
    HAS_XGB,
    HAS_LGBM,
    HAS_CAT,
    setup_plot_style,
    save_figure,
    load_database,
    split_train_test,
    build_base_model,
    run_toc_optimizer,
)

OUT_DIR = RESULTS_DIR / "main2_scaling_bounds"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = OUT_DIR / "checkpoint_10models.json"
FINAL_PARAMS_PATH = OUT_DIR / "updated_all10_params.json"

TOC_POP = 20
TOC_MAX_EVALS = 100


def get_search_specs():
    return [
        {
            "name": "DT",
            "range_str": "max_depth:[3,25], min_split:[4,40], min_leaf:[3,20]",
            "lb": [3.0, 4.0, 3.0],
            "ub": [25.0, 40.0, 20.0],
            "decode": lambda v: {
                "max_depth": int(round(v[0])),
                "min_samples_split": int(round(v[1])),
                "min_samples_leaf": int(round(v[2])),
            },
        },
        {
            "name": "RF",
            "range_str": "n_est:[100,500], depth:[4,20], min_split:[4,40], min_leaf:[3,20], max_feat:{sqrt,log2,0.7}",
            "lb": [100.0, 4.0, 4.0, 3.0, 0.0],
            "ub": [500.0, 20.0, 40.0, 20.0, 2.999],
            "decode": lambda v: {
                "n_estimators": int(round(v[0])),
                "max_depth": int(round(v[1])),
                "min_samples_split": int(round(v[2])),
                "min_samples_leaf": int(round(v[3])),
                "max_features": ["sqrt", "log2", 0.7][int(v[4])],
            },
        },
        {
            "name": "XGBoost",
            "range_str": "n_est:[80,400], lr:[0.01,0.25], depth:[3,8], mcw:[3,15], sub:[0.6,0.95], colsample:[0.6,1.0], l2:[1,10]",
            "lb": [80.0, 0.01, 3.0, 3.0, 0.60, 0.60, 1.0],
            "ub": [400.0, 0.25, 8.0, 15.0, 0.95, 1.00, 10.0],
            "decode": lambda v: {
                "n_estimators": int(round(v[0])),
                "learning_rate": round(float(v[1]), 6),
                "max_depth": int(round(v[2])),
                "min_child_weight": round(float(v[3]), 3),
                "subsample": round(float(v[4]), 4),
                "colsample_bytree": round(float(v[5]), 4),
                "reg_lambda": round(float(v[6]), 4),
            },
        },
        {
            "name": "LightGBM",
            "range_str": "n_est:[80,400], lr:[0.01,0.25], depth:[3,8], leaves:[8,48], min_child:[15,60], sub:[0.6,0.95], l2:[1,10]",
            "lb": [80.0, 0.01, 3.0, 8.0, 15.0, 0.60, 1.0],
            "ub": [400.0, 0.25, 8.0, 48.0, 60.0, 0.95, 10.0],
            "decode": lambda v: {
                "n_estimators": int(round(v[0])),
                "learning_rate": round(float(v[1]), 6),
                "max_depth": int(round(v[2])),
                "num_leaves": int(round(v[3])),
                "min_child_samples": int(round(v[4])),
                "subsample": round(float(v[5]), 4),
                "reg_lambda": round(float(v[6]), 4),
            },
        },
        {
            "name": "CatBoost",
            "range_str": "iter:[100,450], lr:[0.01,0.25], depth:[4,6], l2_leaf_reg:[3,15]",
            "lb": [100.0, 0.01, 4.0, 3.0],
            "ub": [450.0, 0.25, 6.0, 15.0],
            "decode": lambda v: {
                "iterations": int(round(v[0])),
                "learning_rate": round(float(v[1]), 6),
                "depth": int(round(v[2])),
                "l2_leaf_reg": round(float(v[3]), 4),
            },
        },
        {
            "name": "GBDT",
            "range_str": "n_est:[60,260], lr:[0.01,0.20], depth:[3,6], min_split:[10,40], min_leaf:[8,30], sub:[0.6,0.9], max_feat:[0.6,1.0]",
            "lb": [60.0, 0.01, 3.0, 10.0, 8.0, 0.60, 0.60],
            "ub": [260.0, 0.20, 6.0, 40.0, 30.0, 0.90, 1.00],
            "decode": lambda v: {
                "n_estimators": int(round(v[0])),
                "learning_rate": round(float(v[1]), 6),
                "max_depth": int(round(v[2])),
                "min_samples_split": int(round(v[3])),
                "min_samples_leaf": int(round(v[4])),
                "subsample": round(float(v[5]), 4),
                "max_features": round(float(v[6]), 4),
            },
        },
        {
            "name": "AdaBoost",
            "range_str": "n_est:[50,500], lr:[0.01,2.0]",
            "lb": [50.0, 0.01],
            "ub": [500.0, 2.00],
            "decode": lambda v: {
                "n_estimators": int(round(v[0])),
                "learning_rate": round(float(v[1]), 6),
            },
        },
        {
            "name": "KNN",
            "range_str": "StandardScaler; n_neighbors:[3,50], weights=uniform",
            "lb": [3.0],
            "ub": [50.0],
            "decode": lambda v: {
                "n_neighbors": int(round(v[0])),
                "weights": "uniform",
            },
        },
        {
            "name": "BPNN",
            "range_str": "StandardScaler; hidden:[16,160], alpha:[1e-5,1e-1] log, solver:{adam,lbfgs}, max_iter=1000",
            "lb": [16.0, -5.0, 0.0],
            "ub": [160.0, -1.0, 1.0],
            "decode": lambda v: {
                "hidden_layer_sizes": [int(round(v[0]))],
                "alpha": float(10.0 ** float(v[1])),
                "solver": "adam" if v[2] < 0.5 else "lbfgs",
                "max_iter": 1000,
            },
        },
        {
            "name": "SVM",
            "range_str": "StandardScaler; C:[1e-2,1e3] log, gamma:[1e-6,1.0] log, kernel=rbf",
            "lb": [-2.0, -6.0],
            "ub": [3.0, 0.0],
            "decode": lambda v: {
                "C": float(10.0 ** float(v[0])),
                "gamma": float(10.0 ** float(v[1])),
                "kernel": "rbf",
            },
        },
    ]


def _params_for_build(name, params_dict):
    p = dict(params_dict)
    if name == "BPNN" and isinstance(p.get("hidden_layer_sizes"), list):
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
    return p


def load_checkpoint():
    if CKPT_PATH.exists():
        with open(CKPT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_checkpoint(ckpt):
    with open(CKPT_PATH, "w", encoding="utf-8") as f:
        json.dump(ckpt, f, indent=2)


def run_all10_regularized_toc(X_train, y_train, X_test, y_test):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=BASE_SEED)
    ckpt = load_checkpoint()
    specs = get_search_specs()

    missing = []
    if not HAS_XGB:
        missing.append("xgboost")
    if not HAS_LGBM:
        missing.append("lightgbm")
    if not HAS_CAT:
        missing.append("catboost")
    if missing:
        raise ImportError(f"Missing required packages: {missing}")

    summary_rows = []
    all_params = {}
    conv_dict = {}

    for idx_m, sp in enumerate(specs, start=1):
        mname = sp["name"]
        if mname in ckpt:
            rec = ckpt[mname]
            summary_rows.append({k: v for k, v in rec.items() if k not in ("params", "history")})
            all_params[mname] = rec["params"]
            conv_dict[mname] = np.asarray(rec["history"], dtype=float)
            continue

        decode_fn = sp["decode"]

        def fobj(v):
            prm = _params_for_build(mname, decode_fn(v))
            clf = build_base_model(mname, seed=BASE_SEED, use_scaler=True, override_params=prm, n_jobs=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                sc = cross_val_score(clf, X_train, y_train, cv=skf, scoring="accuracy", n_jobs=-1)
            return 1.0 - float(np.mean(sc))

        t0 = time.time()
        best_cost, best_v, hist, best_nfe = run_toc_optimizer(
            fobj, lb=sp["lb"], ub=sp["ub"],
            n_pop=TOC_POP, max_evals=TOC_MAX_EVALS, seed=BASE_SEED,
        )
        tune_s = time.time() - t0
        best_params = decode_fn(best_v)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            t_fit0 = time.perf_counter()
            clf_final = build_base_model(
                mname, seed=BASE_SEED, use_scaler=True,
                override_params=_params_for_build(mname, best_params), n_jobs=1,
            )
            clf_final.fit(X_train, y_train)
            fit_s = time.perf_counter() - t_fit0
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

        tr_acc = float(accuracy_score(y_train, clf_final.predict(X_train)))
        yp = clf_final.predict(X_test)
        te_acc = float(accuracy_score(y_test, yp))
        te_f1 = float(f1_score(y_test, yp, average="macro"))
        cv_acc = 1.0 - float(best_cost)

        extra = ""
        if isinstance(clf_final, DecisionTreeClassifier):
            extra = f"actual_depth={clf_final.get_depth()}, n_leaves={clf_final.get_n_leaves()}"

        rec = {
            "Model": f"TOC-{mname}",
            "Search_Range": sp["range_str"],
            "Best_Params_Str": json.dumps(best_params),
            "Extra_Info": extra,
            "Converged": converged,
            "Best_NFE": int(best_nfe),
            "CV5_Acc": round(cv_acc, 4),
            "Train_Acc": round(tr_acc, 4),
            "Test_Acc": round(te_acc, 4),
            "Test_F1": round(te_f1, 4),
            "Train_Minus_CV": round(tr_acc - cv_acc, 4),
            "Train_Minus_Test": round(tr_acc - te_acc, 4),
            "Offline_Opt_Time_s": round(tune_s, 2),
            "Single_Fit_Time_s": round(fit_s, 3),
            "params": best_params,
            "history": hist.tolist(),
        }
        ckpt[mname] = rec
        save_checkpoint(ckpt)

        summary_rows.append({k: v for k, v in rec.items() if k not in ("params", "history")})
        all_params[mname] = best_params
        conv_dict[mname] = hist
        print(f"[{idx_m:2d}/10] TOC-{mname}: CV={cv_acc:.4f}, Train={tr_acc:.4f}, Test={te_acc:.4f} ({tune_s:.1f}s)")

    with open(FINAL_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_params, f, indent=2)

    setup_plot_style()
    fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.6))
    panel_tags = list("abcdefghij")
    for ax, tag, sp in zip(axes.ravel(), panel_tags, specs):
        mname = sp["name"]
        hist = conv_dict[mname]
        x_ev = np.arange(1, len(hist) + 1)
        ax.plot(x_ev, hist, color="#1f77b4", linewidth=1.8)
        ax.set_title(f"({tag}) TOC-{mname}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Evaluations (NFE)", fontsize=9)
        ax.set_ylabel("5-Fold CV Error", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.annotate(
            f"Final: {hist[-1]:.4f}",
            xy=(x_ev[-1], hist[-1]),
            xytext=(0.42, 0.78),
            textcoords="axes fraction",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.9),
        )
    fig.suptitle(
        f"TOC Convergence Curves of 10 Regularized Models (pop={TOC_POP}, NFE={TOC_MAX_EVALS})",
        y=1.01, fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    save_figure(fig, OUT_DIR, "Fig5_All10_TOC_Convergence")

    return pd.DataFrame(summary_rows), all_params


def compare_controlled_scaling(X, y, tr_idx, te_idx, all_params):
    rows = []
    for mname in ["BPNN", "SVM", "KNN"]:
        p_orig = dict(LOCKED_PARAMS[mname])
        p_new = _params_for_build(mname, all_params[mname])
        groups = [
            ("A_Unscaled_Baseline", False, p_orig),
            ("B_Scaled_Baseline", True, p_orig),
            ("C_Scaled_Tuned", True, p_new),
        ]
        if mname == "KNN":
            p_dist = dict(p_new, weights="distance")
            groups.append(("C2_Scaled_Tuned_Distance", True, p_dist))

        for tag, use_sc, prm in groups:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf0 = build_base_model(mname, seed=BASE_SEED, use_scaler=use_sc, override_params=prm, n_jobs=1)
                clf0.fit(X.iloc[tr_idx], y[tr_idx])
                o_tr = float(accuracy_score(y[tr_idx], clf0.predict(X.iloc[tr_idx])))
                yp0 = clf0.predict(X.iloc[te_idx])
                o_te = float(accuracy_score(y[te_idx], yp0))
                o_f1 = float(f1_score(y[te_idx], yp0, average="macro"))

                te_list, f1_list = [], []
                for sd in REPEATED_SEEDS:
                    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=sd)
                    ti, vi = next(sss.split(X, y))
                    c = build_base_model(mname, seed=sd, use_scaler=use_sc, override_params=prm, n_jobs=1)
                    c.fit(X.iloc[ti], y[ti])
                    yp = c.predict(X.iloc[vi])
                    te_list.append(accuracy_score(y[vi], yp))
                    f1_list.append(f1_score(y[vi], yp, average="macro"))

            rows.append({
                "Model": mname,
                "Control_Group": tag,
                "Use_StandardScaler": use_sc,
                "Train_Acc": round(o_tr, 4),
                "Test_Acc": round(o_te, 4),
                "Test_F1": round(o_f1, 4),
                "Rep10_Test_Acc_Mean": round(float(np.mean(te_list)), 4),
                "Rep10_Test_Acc_SD": round(float(np.std(te_list, ddof=1)), 4),
                "Rep10_Test_F1_Mean": round(float(np.mean(f1_list)), 4),
            })

    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    _, X, y, _ = load_database(n_features=9)
    tr_idx, te_idx = split_train_test(len(y))
    X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
    y_train, y_test = y[tr_idx], y[te_idx]

    df_sum, all_params = run_all10_regularized_toc(X_train, y_train, X_test, y_test)
    df_ctrl = compare_controlled_scaling(X, y, tr_idx, te_idx, all_params)

    out_xlsx = OUT_DIR / "main2_all10_regularized_toc_results.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_sum.to_excel(writer, sheet_name="All10_Regularized_TOC", index=False)
        df_ctrl.to_excel(writer, sheet_name="Controlled_Scaling_BPNN_SVM_KNN", index=False)

    print(f"main2 finished in {time.time() - t0:.1f}s -> {out_xlsx}")


if __name__ == "__main__":
    main()
