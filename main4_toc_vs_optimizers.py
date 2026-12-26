import config
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, recall_score

from config import (
    RESULTS_DIR,
    BASE_SEED,
    HAS_LGBM,
    HAS_OPTUNA,
    LGBMClassifier,
    optuna,
    setup_plot_style,
    save_figure,
    load_database,
    split_train_test,
    run_toc_optimizer,
)

OUT_DIR = RESULTS_DIR / "main4_toc_benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOC_POP = 20
N_EVALS = 100
OPT_SEEDS = [11, 22, 33, 44, 55]

LB = [80.0, 0.01, 3.0, 8.0, 15.0, 0.60, 1.0]
UB = [400.0, 0.25, 8.0, 48.0, 60.0, 0.95, 10.0]


def decode_lgbm_vec(v):
    return {
        "n_estimators": int(round(v[0])),
        "learning_rate": round(float(v[1]), 6),
        "max_depth": int(round(v[2])),
        "num_leaves": int(round(v[3])),
        "min_child_samples": int(round(v[4])),
        "subsample": round(float(v[5]), 4),
        "reg_lambda": round(float(v[6]), 4),
    }


def build_lgbm_from_vec(v):
    p = decode_lgbm_vec(v)
    return LGBMClassifier(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        num_leaves=p["num_leaves"],
        min_child_samples=p["min_child_samples"],
        subsample=p["subsample"],
        subsample_freq=1,
        reg_lambda=p["reg_lambda"],
        random_state=BASE_SEED,
        verbose=-1,
        n_jobs=1,
    )


def run_random_search(fobj, lb, ub, max_evals, seed):
    rng = np.random.RandomState(seed)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    best_cost = np.inf
    best_pos = None
    best_nfe = 0
    hist = []
    for i in range(1, max_evals + 1):
        x = rng.rand(len(lb)) * (ub - lb) + lb
        c = float(fobj(x))
        if c < best_cost:
            best_cost = c
            best_pos = x.copy()
            best_nfe = i
        hist.append(best_cost)
    return best_cost, best_pos, np.asarray(hist, dtype=float), best_nfe


def run_optuna_tpe(fobj, lb, ub, max_evals, seed):
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    best_cost = np.inf
    best_pos = None
    best_nfe = 0
    hist = []
    nfe = 0

    def objective(trial):
        nonlocal best_cost, best_pos, best_nfe, nfe
        x = np.array([
            trial.suggest_float(f"p{i}", float(lb[i]), float(ub[i]))
            for i in range(len(lb))
        ])
        c = float(fobj(x))
        nfe += 1
        if c < best_cost:
            best_cost = c
            best_pos = x.copy()
            best_nfe = nfe
        hist.append(best_cost)
        return c

    study.optimize(objective, n_trials=max_evals, show_progress_bar=False)
    return best_cost, best_pos, np.asarray(hist, dtype=float), best_nfe


def eval_final_lgbm(clf, X_train, y_train, X_test, y_test):
    clf.fit(X_train, y_train)
    tr_acc = float(accuracy_score(y_train, clf.predict(X_train)))
    yp = clf.predict(X_test)
    rec = recall_score(y_test, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
    return {
        "Train_Acc": tr_acc,
        "Test_Acc": float(accuracy_score(y_test, yp)),
        "Test_F1_Macro": float(f1_score(y_test, yp, average="macro")),
        "StageIII_Recall": float(rec[2]),
        "StageIV_Recall": float(rec[3]),
    }


def main():
    if not HAS_LGBM:
        raise ImportError("lightgbm is required")
    if not HAS_OPTUNA:
        raise ImportError("optuna is required")

    t0 = time.time()
    _, X, y, _ = load_database(n_features=9)
    tr_idx, te_idx = split_train_test(len(y))
    X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
    y_train, y_test = y[tr_idx], y[te_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=BASE_SEED)

    raw_rows = []
    conv_curves = {}

    t_s = time.time()
    clf_def = LGBMClassifier(random_state=BASE_SEED, verbose=-1, n_jobs=1)
    cv_def = float(np.mean(cross_val_score(clf_def, X_train, y_train, cv=skf, scoring="accuracy", n_jobs=-1)))
    m_def = eval_final_lgbm(clf_def, X_train, y_train, X_test, y_test)
    raw_rows.append({
        "Optimizer": "Default",
        "Opt_Seed": BASE_SEED,
        "N_Evals": 1,
        "Unique_Configs": 1,
        "Best_NFE": 1,
        "CV5_Acc": cv_def,
        **m_def,
        "Wall_Time_s": round(time.time() - t_s, 2),
        "Decoded_Best_Params": "default",
    })
    conv_curves["Default"] = [np.full(N_EVALS, 1.0 - cv_def)]

    method_runners = [
        ("Random Search", lambda fobj, sd: run_random_search(fobj, LB, UB, N_EVALS, sd)),
        ("Bayesian (Optuna TPE)", lambda fobj, sd: run_optuna_tpe(fobj, LB, UB, N_EVALS, sd)),
        (f"TOC (pop={TOC_POP})", lambda fobj, sd: run_toc_optimizer(fobj, LB, UB, n_pop=TOC_POP, max_evals=N_EVALS, seed=sd)),
    ]

    for m_name, runner in method_runners:
        conv_curves[m_name] = []
        for sd in OPT_SEEDS:
            seen_configs = set()

            def fobj(v):
                dec = decode_lgbm_vec(v)
                seen_configs.add(tuple(dec.values()))
                clf = build_lgbm_from_vec(v)
                scores = cross_val_score(clf, X_train, y_train, cv=skf, scoring="accuracy", n_jobs=-1)
                return 1.0 - float(np.mean(scores))

            ts = time.time()
            bc, bp, hist, best_nfe = runner(fobj, sd)
            dt = time.time() - ts
            clf_best = build_lgbm_from_vec(bp)
            met = eval_final_lgbm(clf_best, X_train, y_train, X_test, y_test)
            dec_best = decode_lgbm_vec(bp)

            raw_rows.append({
                "Optimizer": m_name,
                "Opt_Seed": sd,
                "N_Evals": N_EVALS,
                "Unique_Configs": len(seen_configs),
                "Best_NFE": best_nfe,
                "CV5_Acc": 1.0 - bc,
                **met,
                "Wall_Time_s": round(dt, 2),
                "Decoded_Best_Params": str(dec_best),
            })
            conv_curves[m_name].append(hist)
            print(f"[{m_name}] seed={sd}: CV={1 - bc:.4f}, Test={met['Test_Acc']:.4f} ({dt:.1f}s)")

    df_raw = pd.DataFrame(raw_rows)
    df_sum = (
        df_raw.groupby("Optimizer", sort=False)
        .agg(
            N_Runs=("Opt_Seed", "count"),
            N_Evals=("N_Evals", "first"),
            Unique_Configs_Mean=("Unique_Configs", "mean"),
            Best_NFE_Mean=("Best_NFE", "mean"),
            CV5_Acc_Mean=("CV5_Acc", "mean"),
            CV5_Acc_SD=("CV5_Acc", "std"),
            Train_Acc_Mean=("Train_Acc", "mean"),
            Test_Acc_Mean=("Test_Acc", "mean"),
            Test_Acc_SD=("Test_Acc", "std"),
            Test_F1_Mean=("Test_F1_Macro", "mean"),
            StageIII_Recall_Mean=("StageIII_Recall", "mean"),
            StageIV_Recall_Mean=("StageIV_Recall", "mean"),
            Wall_Time_Mean_s=("Wall_Time_s", "mean"),
        )
        .reset_index()
    )

    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    palette = {
        "Default": "#7f7f7f",
        "Random Search": "#2ca02c",
        "Bayesian (Optuna TPE)": "#1f77b4",
        f"TOC (pop={TOC_POP})": "#d62728",
    }
    x_ev = np.arange(1, N_EVALS + 1)
    for opt_name, arrs in conv_curves.items():
        mat = np.vstack([a[:N_EVALS] for a in arrs])
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
        col = palette[opt_name]
        ls = "--" if opt_name == "Default" else "-"
        ax.plot(x_ev, mu, label=f"{opt_name} (Final Err={mu[-1]:.4f})", color=col, linestyle=ls, linewidth=2.0)
        if opt_name != "Default":
            ax.fill_between(x_ev, mu - sd, mu + sd, color=col, alpha=0.15)
    ax.set_xlabel("Number of 5-Fold CV Evaluations (NFE)")
    ax.set_ylabel("Best 5-Fold CV Error (1 - Accuracy)")
    ax.set_title(f"LightGBM Hyperparameter Optimization Comparison (pop={TOC_POP}, NFE={N_EVALS}, 5 Seeds)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    plt.tight_layout()
    save_figure(fig, OUT_DIR, "Fig_LightGBM_Optimizer_Comparison")

    out_xlsx = OUT_DIR / "main4_toc_vs_optimizers_results.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_sum.to_excel(writer, sheet_name="Optimizer_Summary", index=False)
        df_raw.to_excel(writer, sheet_name="Optimizer_Raw_Runs", index=False)

    print(f"main4 finished in {time.time() - t0:.1f}s -> {out_xlsx}")


if __name__ == "__main__":
    main()
