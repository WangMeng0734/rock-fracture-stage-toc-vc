import config
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    RESULTS_DIR,
    FEATS_9,
    STAGE_LABELS,
    BASE_SEED,
    HAS_SHAP,
    shap,
    resolve_model_path,
    setup_plot_style,
    save_figure,
    load_database,
    split_train_test,
)

OUT_DIR = RESULTS_DIR / "main6_shap_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BACKGROUND = 60
N_SHAP_SAMPLES = 512


def normalize_shap_to_3d(sv):
    if isinstance(sv, list):
        return np.stack([np.asarray(a, dtype=float) for a in sv], axis=-1)
    arr = np.asarray(sv, dtype=float)
    assert arr.ndim == 3
    return arr


def build_stratified_background(X_train, y_train, spec_train, n_per_cell=5, seed=BASE_SEED):
    rng = np.random.RandomState(seed)
    chosen = []
    for sp in ["G1", "S1", "M1"]:
        for k in range(4):
            idx = np.where((spec_train == sp) & (y_train == k))[0]
            take = min(n_per_cell, len(idx))
            if take > 0:
                chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    return X_train.iloc[chosen].reset_index(drop=True)


def main():
    if not HAS_SHAP:
        raise ImportError("shap is required")

    t0 = time.time()
    model_path = resolve_model_path()
    if not model_path.exists():
        raise FileNotFoundError(str(model_path))
    model = joblib.load(model_path)

    df12, _, y, spec = load_database(n_features=12, align_clean_b=True)
    X = df12[FEATS_9].copy()
    sat_mask_all = (df12["E"].values >= 65535.0) | (df12["D"].values >= 1.0e6)

    tr_idx, te_idx = split_train_test(len(df12))
    X_train = X.iloc[tr_idx].reset_index(drop=True)
    y_train = y[tr_idx]
    spec_train = spec[tr_idx]

    X_test = X.iloc[te_idx].reset_index(drop=True)
    y_test = y[te_idx]
    spec_test = spec[te_idx]
    clean_test_mask = ~sat_mask_all[te_idx]

    bg = build_stratified_background(X_train, y_train, spec_train, n_per_cell=5, seed=BASE_SEED)

    def predict_proba_df(arr):
        return model.predict_proba(pd.DataFrame(arr, columns=FEATS_9))

    np.random.seed(BASE_SEED)
    explainer = shap.KernelExplainer(predict_proba_df, bg.values)
    raw_sv = explainer.shap_values(X_test.values, nsamples=N_SHAP_SAMPLES, silent=True)
    sv = normalize_shap_to_3d(raw_sv)

    assert sv.shape == (len(X_test), len(FEATS_9), 4)
    assert np.isfinite(sv).all()
    expected = np.asarray(explainer.expected_value, dtype=float)
    recon = expected[None, :] + sv.sum(axis=1)
    true_p = predict_proba_df(X_test.values)
    max_err = float(np.max(np.abs(recon - true_p)))
    mean_err = float(np.mean(np.abs(recon - true_p)))
    assert max_err < 1e-4

    abs_sv = np.abs(sv)

    df_global = pd.DataFrame(abs_sv.mean(axis=0), index=FEATS_9, columns=STAGE_LABELS)
    df_global["Total_Mean_AbsSHAP"] = df_global.sum(axis=1)
    df_global = df_global.sort_values("Total_Mean_AbsSHAP", ascending=False)

    pf_s1 = float(df_global.loc["PF", "Stage I"])
    pf_s2 = float(df_global.loc["PF", "Stage II"])
    pf_pct = 100.0 * (pf_s2 - pf_s1) / pf_s1

    lith_all_rows = []
    lith_cond_rows = []
    for rock in ["G1", "S1", "M1"]:
        m_r = spec_test == rock
        sub_all = abs_sv[m_r].mean(axis=0)
        for fi, feat in enumerate(FEATS_9):
            lith_all_rows.append({
                "Specimen": rock,
                "Feature": feat,
                "Stage I": float(sub_all[fi, 0]),
                "Stage II": float(sub_all[fi, 1]),
                "Stage III": float(sub_all[fi, 2]),
                "Stage IV": float(sub_all[fi, 3]),
                "Total": float(sub_all[fi].sum()),
            })
            cond_vals = []
            for k in range(4):
                m_rk = (spec_test == rock) & (y_test == k)
                cond_vals.append(float(abs_sv[m_rk, fi, k].mean()) if m_rk.sum() > 0 else np.nan)
            lith_cond_rows.append({
                "Specimen": rock,
                "Feature": feat,
                "True_Stage_I_SHAP_c0": cond_vals[0],
                "True_Stage_II_SHAP_c1": cond_vals[1],
                "True_Stage_III_SHAP_c2": cond_vals[2],
                "True_Stage_IV_SHAP_c3": cond_vals[3],
                "Mean_Across_TrueStages": float(np.nanmean(cond_vals)),
            })

    df_lith_all = pd.DataFrame(lith_all_rows)
    df_lith_cond = pd.DataFrame(lith_cond_rows)

    setup_plot_style()
    stage_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    feat_order = df_global.index.tolist()

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    dp = df_global.iloc[::-1]
    left = np.zeros(len(dp))
    for k, st in enumerate(STAGE_LABELS):
        vals = dp[st].values
        ax.barh(dp.index, vals, left=left, color=stage_colors[k], label=st, edgecolor="white", linewidth=0.4)
        left += vals
    ax.set_xlabel("Mean |SHAP Value| (Probability Space)")
    ax.set_ylabel("AE Feature")
    ax.set_title("Global Feature Contributions of the TOC-VC Ensemble")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    save_figure(fig, OUT_DIR, "Fig12_Ensemble_SHAP_Global")

    fig = plt.figure(figsize=(14.0, 10.2))
    for k in range(4):
        plt.subplot(2, 2, k + 1)
        shap.summary_plot(
            sv[:, :, k], X_test, feature_names=FEATS_9,
            plot_type="dot", show=False, plot_size=None, color_bar=(k in (1, 3)),
        )
        plt.title(f"{STAGE_LABELS[k]} - SHAP Beeswarm Summary", fontsize=11.5, fontweight="bold")
        plt.xlabel("SHAP Value (Impact on Stage Probability)", fontsize=10)
    plt.tight_layout()
    save_figure(fig, OUT_DIR, "Fig13_SHAP_Beeswarm_4Stages")

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(
        df_global[STAGE_LABELS], annot=True, fmt=".3f", cmap="YlOrRd",
        linewidths=0.5, cbar_kws={"label": "Mean |SHAP Value|"}, ax=ax,
    )
    ax.set_title("Stage-Dependent Feature Importance Heatmap (TOC-VC Ensemble)")
    ax.set_ylabel("AE Feature")
    save_figure(fig, OUT_DIR, "Fig14_SHAP_Heatmap_By_Stage")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
    rock_titles = {"G1": "Granite (G1)", "S1": "Sandstone (S1)", "M1": "Marble (M1)"}
    cond_cols = ["True_Stage_I_SHAP_c0", "True_Stage_II_SHAP_c1", "True_Stage_III_SHAP_c2", "True_Stage_IV_SHAP_c3"]
    for ax, rock in zip(axes, ["G1", "S1", "M1"]):
        sub = df_lith_cond[df_lith_cond["Specimen"] == rock].set_index("Feature").loc[feat_order[::-1]]
        left = np.zeros(len(sub))
        for k, col in enumerate(cond_cols):
            vals = sub[col].fillna(0).values
            ax.barh(sub.index, vals, left=left, color=stage_colors[k], label=STAGE_LABELS[k], edgecolor="white", linewidth=0.3)
            left += vals
        ax.set_title(f"{rock_titles[rock]} (Conditioned on True Stage)", fontweight="bold")
        ax.set_xlabel("Conditional Mean |SHAP Value|")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("AE Feature")
    axes[2].legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.suptitle("Lithology- and Stage-Conditioned SHAP Contributions (TOC-VC Ensemble)", y=1.02, fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, OUT_DIR, "Fig_SHAP_Conditional_By_Lithology")

    rock_palette = {"G1": "#1f77b4", "S1": "#ff7f0e", "M1": "#2ca02c"}
    for fig_no, feat_name in [("Fig15", "CF"), ("Fig16", "D"), ("Fig17", "PF")]:
        fi = FEATS_9.index(feat_name)
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
        xv_all = X_test[feat_name].values
        mask_view = clean_test_mask.copy()
        if feat_name == "D":
            p99 = np.percentile(xv_all[mask_view], 99)
            mask_view = mask_view & (xv_all <= p99)

        for k, ax in enumerate(axes.ravel()):
            xv = xv_all[mask_view]
            yv = sv[mask_view, fi, k]
            for rk in ["G1", "S1", "M1"]:
                rm = spec_test[mask_view] == rk
                ax.scatter(xv[rm], yv[rm], s=14, alpha=0.65, color=rock_palette[rk], label=rk, linewidths=0)
            q_bins = np.unique(np.quantile(xv, np.linspace(0, 1, 13)))
            if len(q_bins) >= 4:
                bx, by = [], []
                for b0, b1 in zip(q_bins[:-1], q_bins[1:]):
                    bm = (xv >= b0) & (xv <= b1)
                    if bm.sum() >= 5:
                        bx.append(np.median(xv[bm]))
                        by.append(np.median(yv[bm]))
                ax.plot(bx, by, color="black", linewidth=2.0, label="Binned median")
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
            ax.set_xlabel(f"{feat_name} Value")
            ax.set_ylabel(f"SHAP Value ({STAGE_LABELS[k]})")
            ax.set_title(f"{feat_name} Dependence - {STAGE_LABELS[k]}")
            ax.grid(True, linestyle="--", alpha=0.35)
            if k == 0:
                ax.legend(loc="best", fontsize=8.5, frameon=True)
        fig.suptitle(
            f"SHAP Dependence Plots of {feat_name} (TOC-VC, Excluding Saturated Windows)",
            y=1.01, fontsize=11.8, fontweight="bold",
        )
        plt.tight_layout()
        save_figure(fig, OUT_DIR, f"{fig_no}_SHAP_Dependence_{feat_name}")

    df_audit = pd.DataFrame([{
        "Explained_Model": "TOC-VC (OOF-Weighted Ensemble)",
        "Background_Method": "Stratified sampling by (Specimen x Stage)",
        "Background_N": len(bg),
        "Test_N": len(X_test),
        "Clean_NonSaturated_Test_N": int(clean_test_mask.sum()),
        "KernelSHAP_nsamples": N_SHAP_SAMPLES,
        "Mean_Abs_Additivity_Error": mean_err,
        "Max_Abs_Additivity_Error": max_err,
        "PF_StageI": pf_s1,
        "PF_StageII": pf_s2,
        "PF_StageI_to_II_PctChange": round(pf_pct, 2),
    }])

    out_xlsx = OUT_DIR / "main6_shap_analysis_results.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_global.to_excel(writer, sheet_name="Global_Stage_SHAP")
        df_lith_cond.to_excel(writer, sheet_name="Cond_Lithology_TrueStage_SHAP", index=False)
        df_lith_all.to_excel(writer, sheet_name="Overall_Lithology_SHAP", index=False)
        df_audit.to_excel(writer, sheet_name="Summary_and_Additivity", index=False)

    np.savez_compressed(
        OUT_DIR / "ensemble_shap_values.npz",
        shap_values=sv,
        expected_value=expected,
        X_test=X_test.values,
        y_test=y_test,
        spec_test=spec_test,
        features=np.array(FEATS_9),
    )

    print(f"main6 finished in {time.time() - t0:.1f}s -> {out_xlsx}")


if __name__ == "__main__":
    main()
