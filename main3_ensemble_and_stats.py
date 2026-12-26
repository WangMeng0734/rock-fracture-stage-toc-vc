import config
import json
import time
import platform
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import binomtest
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_score,
)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    cohen_kappa_score,
    f1_score,
)

from config import (
    RESULTS_DIR,
    FEATS_9,
    FEATS_12,
    STAGE_LABELS,
    BASE_SEED,
    REPEATED_SEEDS,
    HAS_XGB,
    HAS_LGBM,
    HAS_CAT,
    resolve_params_path,
    setup_plot_style,
    save_figure,
    load_database,
    split_train_test,
    build_base_model,
    compute_multiclass_metrics,
    RavelPredict,
    PrefitSoftVotingClassifier,
)

OUT_DIR = RESULTS_DIR / "main3_ensemble_stats"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_tree_candidates():
    cands = ["RF", "AdaBoost", "GBDT"]
    if HAS_XGB:
        cands.insert(1, "XGBoost")
    if HAS_LGBM:
        cands.insert(2, "LightGBM")
    if HAS_CAT:
        cands.insert(3, "CatBoost")
    return cands


def load_all10_regularized_params():
    p = resolve_params_path()
    if not p.exists():
        raise FileNotFoundError(str(p))
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    if "BPNN" in d and isinstance(d["BPNN"].get("hidden_layer_sizes"), list):
        d["BPNN"]["hidden_layer_sizes"] = tuple(d["BPNN"]["hidden_layer_sizes"])
    return d


def mcnemar_exact(y_true, pred_a, pred_b):
    ca = pred_a == y_true
    cb = pred_b == y_true
    n10 = int(np.sum(ca & (~cb)))
    n01 = int(np.sum((~ca) & cb))
    n_disc = n10 + n01
    if n_disc == 0:
        return n10, n01, 1.0, 1.0
    p_exact = float(binomtest(min(n10, n01), n_disc, 0.5).pvalue)
    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if abs(n10 - n01) > 0 else 0.0
    p_chi2 = float(1.0 - stats.chi2.cdf(chi2_cc, df=1))
    return n10, n01, p_exact, p_chi2


def block_bootstrap_ci(y_true, y_pred, spec_arr, time_arr, block_sec=3.0, n_boot=2000, seed=BASE_SEED):
    rng = np.random.RandomState(seed)
    correct = (y_true == y_pred).astype(float)
    blocks = []
    for sp in np.unique(spec_arr):
        m = spec_arr == sp
        b_ids = np.floor(time_arr[m] / block_sec).astype(int)
        c_sub = correct[m]
        for bid in np.unique(b_ids):
            blocks.append(c_sub[b_ids == bid])

    n_blocks = len(blocks)
    boot_accs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen = rng.randint(0, n_blocks, size=n_blocks)
        num = sum(blocks[i].sum() for i in chosen)
        den = sum(len(blocks[i]) for i in chosen)
        boot_accs[b] = num / den
    return float(np.percentile(boot_accs, 2.5)), float(np.percentile(boot_accs, 97.5)), n_blocks


def run_cv_only_feature_ablation():
    _, X12, y, _ = load_database(n_features=12, align_clean_b=True)
    tr_idx, _ = split_train_test(len(y))
    X_tr, y_tr = X12.iloc[tr_idx], y[tr_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=BASE_SEED)

    candidates = [
        ("12 features (Full)", FEATS_12),
        ("11 features (Drop R)", ["C", "E", "D", "A", "F", "ASL", "CP", "S", "CF", "PF", "B"]),
        ("10 features (Drop R, S)", ["C", "E", "D", "A", "F", "ASL", "CP", "CF", "PF", "B"]),
        ("9 features (Selected)", FEATS_9),
        ("8 features (Drop R, E, S, CP)", ["C", "D", "A", "F", "ASL", "CF", "PF", "B"]),
        ("8 features (Drop R, E, S, F)", ["C", "D", "A", "ASL", "CP", "CF", "PF", "B"]),
        ("7 features (Core 7)", ["C", "E", "D", "ASL", "CF", "PF", "B"]),
    ]

    rows = []
    for label, cols in candidates:
        clf = GradientBoostingClassifier(random_state=BASE_SEED)
        cv_acc = cross_val_score(clf, X_tr[cols], y_tr, cv=skf, scoring="accuracy", n_jobs=-1)
        cv_f1 = cross_val_score(clf, X_tr[cols], y_tr, cv=skf, scoring="f1_macro", n_jobs=-1)

        t0 = time.perf_counter()
        clf.fit(X_tr[cols], y_tr)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(10):
            _ = clf.predict(X_tr[cols].iloc[:200])
        inf_ms = (time.perf_counter() - t1) / (10 * 200) * 1000.0

        rows.append({
            "Subset_Name": label,
            "N_Features": len(cols),
            "Features": ", ".join(cols),
            "Train_CV5_Acc_Mean": round(float(np.mean(cv_acc)), 4),
            "Train_CV5_Acc_SD": round(float(np.std(cv_acc, ddof=1)), 4),
            "Train_CV5_F1_Mean": round(float(np.mean(cv_f1)), 4),
            "Train_CV5_F1_SD": round(float(np.std(cv_f1, ddof=1)), 4),
            "Train_Fit_Time_s": round(fit_s, 3),
            "Infer_ms_per_Win": round(inf_ms, 4),
        })
    return pd.DataFrame(rows)


def fit_oof_ensemble(X_tr, y_tr, tree_cands, all_params, seed=BASE_SEED):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    n_tr = len(y_tr)
    oof_probas = {m: np.zeros((n_tr, 4), dtype=float) for m in tree_cands}
    oof_preds = {m: np.zeros(n_tr, dtype=int) for m in tree_cands}

    for tr_i, va_i in skf.split(X_tr, y_tr):
        for m in tree_cands:
            est = RavelPredict(build_base_model(m, seed=seed, override_params=all_params.get(m), n_jobs=1))
            est.fit(X_tr.iloc[tr_i], y_tr[tr_i])
            p = est.predict_proba(X_tr.iloc[va_i])
            oof_probas[m][va_i] = p
            oof_preds[m][va_i] = np.argmax(p, axis=1)

    oof_accs_all = {m: float(accuracy_score(y_tr, oof_preds[m])) for m in tree_cands}
    ranked = sorted(tree_cands, key=lambda m: oof_accs_all[m], reverse=True)
    top5 = ranked[: min(5, len(ranked))]

    w_raw = np.array([oof_accs_all[m] for m in top5], dtype=float)
    w_oof = w_raw / w_raw.sum()

    P_oof_stack = np.stack([oof_probas[m] for m in top5], axis=0)
    oof_proba_vc_oof = np.tensordot(w_oof, P_oof_stack, axes=(0, 0))
    oof_proba_vc_eq = P_oof_stack.mean(axis=0)
    vc_oof_cv_acc = float(accuracy_score(y_tr, np.argmax(oof_proba_vc_oof, axis=1)))
    vc_eq_cv_acc = float(accuracy_score(y_tr, np.argmax(oof_proba_vc_eq, axis=1)))

    meta_X_tr = np.hstack([oof_probas[m] for m in top5])
    meta_clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    stack_cv_acc = float(np.mean(cross_val_score(meta_clf, meta_X_tr, y_tr, cv=skf, scoring="accuracy")))
    meta_clf.fit(meta_X_tr, y_tr)

    fitted_ests = []
    for m in top5:
        est = RavelPredict(build_base_model(m, seed=seed, override_params=all_params.get(m), n_jobs=1))
        est.fit(X_tr, y_tr)
        fitted_ests.append((m, est))

    vc_oof = PrefitSoftVotingClassifier(fitted_ests, weights=w_oof, threads=None).fit(X_tr, y_tr)
    vc_eq = PrefitSoftVotingClassifier(fitted_ests, weights=None, threads=None).fit(X_tr, y_tr)

    return {
        "oof_accs_all": oof_accs_all,
        "top5": top5,
        "w_oof": dict(zip(top5, w_oof.tolist())),
        "vc_oof_cv_acc": vc_oof_cv_acc,
        "vc_eq_cv_acc": vc_eq_cv_acc,
        "stack_cv_acc": stack_cv_acc,
        "fitted_ests": fitted_ests,
        "vc_oof": vc_oof,
        "vc_eq": vc_eq,
        "meta_clf": meta_clf,
    }


def predict_stacking(fitted_ests, meta_clf, X):
    P = np.hstack([est.predict_proba(X) for _, est in fitted_ests])
    return meta_clf.predict(P), meta_clf.predict_proba(P)


def predict_hard_voting(fitted_ests, X):
    preds = np.vstack([est.predict(X) for _, est in fitted_ests])
    return np.apply_along_axis(lambda col: np.bincount(col, minlength=4).argmax(), 0, preds)


def run_primary_and_repeated10(df, X, y, spec, tree_cands, all_params):
    tr_idx, te_idx = split_train_test(len(y))
    X_tr0, X_te0 = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr0, y_te0 = y[tr_idx], y[te_idx]

    ens0 = fit_oof_ensemble(X_tr0, y_tr0, tree_cands, all_params, seed=BASE_SEED)
    top5 = ens0["top5"]
    fitted0 = dict(ens0["fitted_ests"])

    model_path = OUT_DIR / "TOC_VC_OOF.pkl"
    joblib.dump(ens0["vc_oof"], model_path)

    df_weights = pd.DataFrame([
        {
            "Candidate_Model": f"TOC-{m}",
            "Train_5Fold_OOF_Acc": round(ens0["oof_accs_all"][m], 4),
            "Selected_Top5": m in top5,
            "OOF_Weight": round(ens0["w_oof"].get(m, 0.0), 4),
        }
        for m in sorted(tree_cands, key=lambda k: ens0["oof_accs_all"][k], reverse=True)
    ])

    div_rows = []
    te_tree_preds = {m: fitted0[m].predict(X_te0) for m in top5}
    for i, m1 in enumerate(top5):
        for j, m2 in enumerate(top5):
            if j <= i:
                continue
            div_rows.append({
                "Model_A": f"TOC-{m1}",
                "Model_B": f"TOC-{m2}",
                "Disagreement_Rate": round(float(np.mean(te_tree_preds[m1] != te_tree_preds[m2])), 4),
                "Cohens_Kappa": round(float(cohen_kappa_score(te_tree_preds[m1], te_tree_preds[m2])), 4),
            })
    df_diversity = pd.DataFrame(div_rows)

    main_rows = []
    test_preds = {}
    t_te0 = df["Time_s"].values[te_idx]
    s_te0 = spec[te_idx]

    for m in tree_cands:
        est = (
            fitted0[m]
            if m in fitted0
            else RavelPredict(build_base_model(m, seed=BASE_SEED, override_params=all_params.get(m), n_jobs=1)).fit(X_tr0, y_tr0)
        )
        tr_a = float(accuracy_score(y_tr0, est.predict(X_tr0)))
        yp = est.predict(X_te0)
        pr = est.predict_proba(X_te0)
        ci_lo, ci_hi, _ = block_bootstrap_ci(y_te0, yp, s_te0, t_te0)
        lbl = f"TOC-{m}"
        test_preds[lbl] = yp
        main_rows.append({
            "Model": lbl,
            "Train_Acc": tr_a,
            "Train_CV5_OOF_Acc": ens0["oof_accs_all"][m],
            **compute_multiclass_metrics(y_te0, yp, pr),
            "BlockBoot_95CI_Low": ci_lo,
            "BlockBoot_95CI_High": ci_hi,
            "Train_Minus_Test": tr_a - float(accuracy_score(y_te0, yp)),
        })

    skf0 = StratifiedKFold(n_splits=5, shuffle=True, random_state=BASE_SEED)
    for m in ["DT", "KNN", "BPNN", "SVM"]:
        ov = all_params.get(m)
        clf = build_base_model(m, seed=BASE_SEED, use_scaler=True, override_params=ov, n_jobs=1)
        cv_a = float(np.mean(cross_val_score(clf, X_tr0, y_tr0, cv=skf0, scoring="accuracy", n_jobs=-1)))
        clf.fit(X_tr0, y_tr0)
        tr_a = float(accuracy_score(y_tr0, clf.predict(X_tr0)))
        yp = clf.predict(X_te0)
        pr = clf.predict_proba(X_te0) if hasattr(clf, "predict_proba") else None
        ci_lo, ci_hi, _ = block_bootstrap_ci(y_te0, yp, s_te0, t_te0)
        lbl = f"TOC-{m} (Scaled)" if m in ["KNN", "BPNN", "SVM"] else f"TOC-{m}"
        test_preds[lbl] = yp
        main_rows.append({
            "Model": lbl,
            "Train_Acc": tr_a,
            "Train_CV5_OOF_Acc": cv_a,
            **compute_multiclass_metrics(y_te0, yp, pr),
            "BlockBoot_95CI_Low": ci_lo,
            "BlockBoot_95CI_High": ci_hi,
            "Train_Minus_Test": tr_a - float(accuracy_score(y_te0, yp)),
        })

    yp_oof0 = ens0["vc_oof"].predict(X_te0)
    pr_oof0 = ens0["vc_oof"].predict_proba(X_te0)
    yp_eq0 = ens0["vc_eq"].predict(X_te0)
    pr_eq0 = ens0["vc_eq"].predict_proba(X_te0)
    yp_hv0 = predict_hard_voting(ens0["fitted_ests"], X_te0)
    yp_st0, pr_st0 = predict_stacking(ens0["fitted_ests"], ens0["meta_clf"], X_te0)

    ens_specs = [
        ("TOC-VC (OOF-Weighted)", float(accuracy_score(y_tr0, ens0["vc_oof"].predict(X_tr0))), ens0["vc_oof_cv_acc"], yp_oof0, pr_oof0),
        ("TOC-VC (Equal-Weight)", float(accuracy_score(y_tr0, ens0["vc_eq"].predict(X_tr0))), ens0["vc_eq_cv_acc"], yp_eq0, pr_eq0),
        ("TOC-VC (Hard-Voting)", float(accuracy_score(y_tr0, predict_hard_voting(ens0["fitted_ests"], X_tr0))), np.nan, yp_hv0, None),
        ("Stacking (LR Meta)", float(accuracy_score(y_tr0, predict_stacking(ens0["fitted_ests"], ens0["meta_clf"], X_tr0)[0])), ens0["stack_cv_acc"], yp_st0, pr_st0),
    ]
    for lbl, tr_a, cv_a, yp, pr in ens_specs:
        ci_lo, ci_hi, _ = block_bootstrap_ci(y_te0, yp, s_te0, t_te0)
        test_preds[lbl] = yp
        main_rows.append({
            "Model": lbl,
            "Train_Acc": tr_a,
            "Train_CV5_OOF_Acc": cv_a,
            **compute_multiclass_metrics(y_te0, yp, pr),
            "BlockBoot_95CI_Low": ci_lo,
            "BlockBoot_95CI_High": ci_hi,
            "Train_Minus_Test": tr_a - float(accuracy_score(y_te0, yp)),
        })

    df_main = pd.DataFrame(main_rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)

    mcn_rows = []
    for lbl, yp in test_preds.items():
        if lbl == "TOC-VC (OOF-Weighted)":
            continue
        n10, n01, pe, pc = mcnemar_exact(y_te0, yp_oof0, yp)
        mcn_rows.append({
            "Comparison": f"TOC-VC(OOF) vs {lbl}",
            "VC_Right_Other_Wrong": n10,
            "VC_Wrong_Other_Right": n01,
            "Diff_Correct_Windows": n10 - n01,
            "Exact_McNemar_p": round(pe, 4),
            "Chi2_CC_p": round(pc, 4),
        })
    df_mcnemar = pd.DataFrame(mcn_rows)

    rep_rows = []
    for r_i, sd in enumerate(REPEATED_SEEDS):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=sd)
        ti, vi = next(sss.split(X, y))
        X_tr, X_te = X.iloc[ti], X.iloc[vi]
        y_tr, y_te = y[ti], y[vi]

        ens = fit_oof_ensemble(X_tr, y_tr, tree_cands, all_params, seed=sd)
        fd = dict(ens["fitted_ests"])
        for m in tree_cands:
            est = (
                fd[m]
                if m in fd
                else RavelPredict(build_base_model(m, seed=sd, override_params=all_params.get(m), n_jobs=1)).fit(X_tr, y_tr)
            )
            yp = est.predict(X_te)
            pr = est.predict_proba(X_te)
            rep_rows.append({
                "Seed": sd,
                "Model": f"TOC-{m}",
                "Train_Acc": float(accuracy_score(y_tr, est.predict(X_tr))),
                "Train_CV5_OOF_Acc": ens["oof_accs_all"][m],
                **compute_multiclass_metrics(y_te, yp, pr),
            })

        skf_i = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd)
        for m in ["DT", "KNN", "BPNN", "SVM"]:
            ov = all_params.get(m)
            clf = build_base_model(m, seed=sd, use_scaler=True, override_params=ov, n_jobs=1)
            cv_a = float(np.mean(cross_val_score(clf, X_tr, y_tr, cv=skf_i, scoring="accuracy", n_jobs=-1)))
            clf.fit(X_tr, y_tr)
            yp = clf.predict(X_te)
            pr = clf.predict_proba(X_te) if hasattr(clf, "predict_proba") else None
            lbl = f"TOC-{m} (Scaled)" if m in ["KNN", "BPNN", "SVM"] else f"TOC-{m}"
            rep_rows.append({
                "Seed": sd,
                "Model": lbl,
                "Train_Acc": float(accuracy_score(y_tr, clf.predict(X_tr))),
                "Train_CV5_OOF_Acc": cv_a,
                **compute_multiclass_metrics(y_te, yp, pr),
            })

        yp_o = ens["vc_oof"].predict(X_te)
        pr_o = ens["vc_oof"].predict_proba(X_te)
        yp_e = ens["vc_eq"].predict(X_te)
        pr_e = ens["vc_eq"].predict_proba(X_te)
        yp_h = predict_hard_voting(ens["fitted_ests"], X_te)
        yp_s, pr_s = predict_stacking(ens["fitted_ests"], ens["meta_clf"], X_te)

        for lbl, cv_a, yp, pr in [
            ("TOC-VC (OOF-Weighted)", ens["vc_oof_cv_acc"], yp_o, pr_o),
            ("TOC-VC (Equal-Weight)", ens["vc_eq_cv_acc"], yp_e, pr_e),
            ("TOC-VC (Hard-Voting)", np.nan, yp_h, None),
            ("Stacking (LR Meta)", ens["stack_cv_acc"], yp_s, pr_s),
        ]:
            rep_rows.append({
                "Seed": sd,
                "Model": lbl,
                "Train_Acc": np.nan,
                "Train_CV5_OOF_Acc": cv_a,
                **compute_multiclass_metrics(y_te, yp, pr),
            })
        print(f"Split {r_i + 1:2d}/10 (seed={sd}): TOC-VC={accuracy_score(y_te, yp_o):.4f}")

    df_rep_raw = pd.DataFrame(rep_rows)
    vc_by_seed = df_rep_raw[df_rep_raw["Model"] == "TOC-VC (OOF-Weighted)"].set_index("Seed")["Accuracy"]

    rep_sum_rows = []
    for m_name, grp in df_rep_raw.groupby("Model", sort=False):
        acc_s = grp.set_index("Seed")["Accuracy"]
        diff = vc_by_seed - acc_s
        rep_sum_rows.append({
            "Model": m_name,
            "CV5_OOF_Mean": grp["Train_CV5_OOF_Acc"].mean(),
            "Test_Acc_Mean": acc_s.mean(),
            "Test_Acc_SD": acc_s.std(ddof=1),
            "Test_Acc_Min": acc_s.min(),
            "Test_Acc_Max": acc_s.max(),
            "F1_Macro_Mean": grp["F1_Macro"].mean(),
            "AUC_Macro_Mean": grp["AUC_Macro_OvR"].mean(),
            "Paired_Diff_VC_Minus_Model_Mean": diff.mean(),
            "Paired_Diff_SD": diff.std(ddof=1),
            "VC_Wins_Ties_Losses": f"{int((diff > 1e-12).sum())}/{int((diff.abs() <= 1e-12).sum())}/{int((diff < -1e-12).sum())}",
        })
    df_rep_sum = pd.DataFrame(rep_sum_rows).sort_values("Test_Acc_Mean", ascending=False).reset_index(drop=True)

    return (
        df_main, df_mcnemar, df_weights, df_diversity,
        df_rep_sum, df_rep_raw, te_idx, y_te0, yp_oof0,
    )


def analyze_per_class_boundary_and_shift(df, te_idx, y_te0, yp_oof0):
    prec, rec, f1, sup = precision_recall_fscore_support(y_te0, yp_oof0, labels=[0, 1, 2, 3], zero_division=0)
    per_cls = []
    for k in range(4):
        per_cls.append({
            "Stage": STAGE_LABELS[k],
            "Precision": round(float(prec[k]), 4),
            "Recall": round(float(rec[k]), 4),
            "F1_Score": round(float(f1[k]), 4),
            "Support": int(sup[k]),
        })
    per_cls.append({
        "Stage": "Macro Average",
        "Precision": round(float(np.mean(prec)), 4),
        "Recall": round(float(np.mean(rec)), 4),
        "F1_Score": round(float(np.mean(f1)), 4),
        "Support": int(np.sum(sup)),
    })
    df_per_class = pd.DataFrame(per_cls)
    cm_df = pd.DataFrame(
        confusion_matrix(y_te0, yp_oof0, labels=[0, 1, 2, 3]),
        index=[f"True_{s}" for s in STAGE_LABELS],
        columns=[f"Pred_{s}" for s in STAGE_LABELS],
    )

    boundary_map = {}
    dist_all = np.full(len(df), np.nan, dtype=float)
    for sp in ["G1", "S1", "M1"]:
        sub = df[df["Specimen"] == sp]
        t_v = sub["Time_s"].values
        st_v = sub["Stage"].values
        ch = np.where(np.diff(st_v) != 0)[0]
        assert len(ch) == 3
        b_times = [0.5 * (t_v[c] + t_v[c + 1]) for c in ch]
        boundary_map[sp] = b_times
        for r_i, tv in zip(sub.index, t_v):
            dist_all[r_i] = min(abs(tv - bt) for bt in b_times)

    err_flags = (yp_oof0 != y_te0).astype(int)
    dist_te = dist_all[te_idx]
    bins = [0.0, 1.0, 3.0, 5.0, 10.0, 999.0]
    labels = ["0-1 s", "1-3 s", "3-5 s", "5-10 s", ">10 s"]
    b_cat = pd.cut(dist_te, bins=bins, labels=labels, include_lowest=True)

    b_rows = []
    for bl in labels:
        m = b_cat == bl
        n_m = int(m.sum())
        er = float(err_flags[m].mean()) if n_m > 0 else np.nan
        b_rows.append({
            "Distance_to_Boundary": bl,
            "Test_Windows_N": n_m,
            "Misclassified_N": int(err_flags[m].sum()),
            "Error_Rate_Pct": round(100.0 * er, 2) if n_m > 0 else np.nan,
            "Accuracy": round(1.0 - er, 4) if n_m > 0 else np.nan,
        })
    df_boundary_err = pd.DataFrame(b_rows)

    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    xp = np.arange(len(labels))
    bars = ax.bar(
        xp, df_boundary_err["Error_Rate_Pct"].values, width=0.55,
        color="#d62728", alpha=0.82, edgecolor="black", linewidth=0.8,
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Time Distance to Nearest Mechanical Stage Boundary (s)")
    ax.set_ylabel("Misclassification Rate (%)")
    ax.set_ylim(0, max(df_boundary_err["Error_Rate_Pct"].max() * 1.25, 10))
    for rect, val, cnt in zip(bars, df_boundary_err["Error_Rate_Pct"].values, df_boundary_err["Test_Windows_N"].values):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0, val + 0.8,
            f"{val:.1f}%\n(n={cnt})", ha="center", va="bottom", fontsize=8.5,
        )
    ax.set_title("Misclassification Rate vs. Distance to Stage Transition Boundaries (TOC-VC)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    save_figure(fig, OUT_DIR, "Fig_Boundary_Error_Analysis")

    shift_rows = []
    t_te = df["Time_s"].values[te_idx]
    sp_te = df["Specimen"].values[te_idx]
    for delta in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
        y_shifted = np.empty_like(y_te0)
        for i in range(len(te_idx)):
            b_sh = [bt + delta for bt in boundary_map[sp_te[i]]]
            y_shifted[i] = int(np.digitize(t_te[i], b_sh))
        n_flip = int(np.sum(y_shifted != y_te0))
        shift_rows.append({
            "Boundary_Shift_s": f"{delta:+.1f} s",
            "Flipped_Test_Labels_N": n_flip,
            "Flipped_Pct": round(100.0 * n_flip / len(y_te0), 2),
            "FixedPred_Acc_vs_Shifted": round(float(accuracy_score(y_shifted, yp_oof0)), 4),
            "FixedPred_F1_vs_Shifted": round(float(f1_score(y_shifted, yp_oof0, average="macro")), 4),
        })
    df_shift = pd.DataFrame(shift_rows)
    return df_per_class, cm_df, df_boundary_err, df_shift


def benchmark_pretrained_inference_latency(model_path, X_test):
    model = joblib.load(model_path)
    model.threads = 1

    for i in range(20):
        _ = model.predict_proba(X_test.iloc[[i % len(X_test)]])

    rng = np.random.RandomState(BASE_SEED)
    sample_indices = rng.choice(len(X_test), size=min(500, len(X_test)), replace=False)

    t_single = []
    for idx in sample_indices:
        row_df = X_test.iloc[[idx]]
        t0 = time.perf_counter()
        _ = model.predict_proba(row_df)
        t_single.append((time.perf_counter() - t0) * 1000.0)

    t_batch = []
    X_b = X_test.iloc[:100]
    for _ in range(100):
        t0 = time.perf_counter()
        _ = model.predict_proba(X_b)
        t_batch.append((time.perf_counter() - t0) * 1000.0 / len(X_b))

    return pd.DataFrame([
        {
            "Mode": f"Single-Window Inference ({len(sample_indices)} windows, threads=1)",
            "Median_ms": round(float(np.median(t_single)), 3),
            "Mean_ms": round(float(np.mean(t_single)), 3),
            "P95_ms": round(float(np.percentile(t_single, 95)), 3),
            "P99_ms": round(float(np.percentile(t_single, 99)), 3),
            "Hardware_CPU": platform.processor() or platform.machine(),
            "OS_Python": f"{platform.system()} {platform.release()} / Python {platform.python_version()}",
        },
        {
            "Mode": "Batch Inference per Window (batch=100, 100 runs, threads=1)",
            "Median_ms": round(float(np.median(t_batch)), 4),
            "Mean_ms": round(float(np.mean(t_batch)), 4),
            "P95_ms": round(float(np.percentile(t_batch, 95)), 4),
            "P99_ms": round(float(np.percentile(t_batch, 99)), 4),
            "Hardware_CPU": platform.processor() or platform.machine(),
            "OS_Python": f"{platform.system()} {platform.release()} / Python {platform.python_version()}",
        },
    ])


def main():
    t0 = time.time()
    df, X, y, spec = load_database(n_features=9)
    tree_cands = get_tree_candidates()
    all_params = load_all10_regularized_params()

    df_ablation = run_cv_only_feature_ablation()
    (
        df_main, df_mcnemar, df_weights, df_diversity,
        df_rep_sum, df_rep_raw, te_idx, y_te0, yp_oof0,
    ) = run_primary_and_repeated10(df, X, y, spec, tree_cands, all_params)

    df_per_class, cm_df, df_boundary_err, df_shift = analyze_per_class_boundary_and_shift(
        df, te_idx, y_te0, yp_oof0
    )
    df_lat = benchmark_pretrained_inference_latency(OUT_DIR / "TOC_VC_OOF.pkl", X.iloc[te_idx])

    out_xlsx = OUT_DIR / "main3_ensemble_and_stats_results.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_main.to_excel(writer, sheet_name="Main_Split_Results", index=False)
        df_mcnemar.to_excel(writer, sheet_name="McNemar_Tests", index=False)
        df_weights.to_excel(writer, sheet_name="Tree6to5_OOF_Weights", index=False)
        df_diversity.to_excel(writer, sheet_name="Ensemble_Diversity", index=False)
        df_rep_sum.to_excel(writer, sheet_name="Rep10_Stability_Summary", index=False)
        df_rep_raw.to_excel(writer, sheet_name="Rep10_PerSeed_Raw", index=False)
        df_per_class.to_excel(writer, sheet_name="PerClass_Metrics", index=False)
        cm_df.to_excel(writer, sheet_name="ConfusionMatrix")
        df_boundary_err.to_excel(writer, sheet_name="Error_vs_Boundary_Dist", index=False)
        df_shift.to_excel(writer, sheet_name="Boundary_Shift_Sens", index=False)
        df_ablation.to_excel(writer, sheet_name="CV_Feature_Ablation", index=False)
        df_lat.to_excel(writer, sheet_name="Inference_Latency", index=False)

    print(f"main3 finished in {time.time() - t0:.1f}s -> {out_xlsx}")


if __name__ == "__main__":
    main()
