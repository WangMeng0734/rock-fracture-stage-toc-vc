import config
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score

from config import (
    DATA_9_PATH,
    DATA_12_PATH,
    RAW_EVENTS_PATH,
    RESULTS_DIR,
    FEATS_9,
    FEATS_12,
    STAGE_LABELS,
    BASE_SEED,
    setup_plot_style,
    save_figure,
    load_database,
    split_train_test,
    build_base_model,
)

OUT_DIR = RESULTS_DIR / "main1_data_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def audit_sample_hierarchy_and_low_event_windows():
    df9, _, y9, spec9 = load_database(n_features=9)
    raw_npz = np.load(RAW_EVENTS_PATH)

    rock_map = {"G1": "Granite", "S1": "Sandstone", "M1": "Marble"}
    hier_rows = []
    event_audit_rows = []

    for code, rock in rock_map.items():
        t_raw = raw_npz[f"{code}_time"]
        e_raw = raw_npz[f"{code}_E"]
        d_raw = raw_npz[f"{code}_D"]
        n_win_pre = int(raw_npz[f"{code}_n_win_pre"][0])
        n_raw = int(len(t_raw))

        tg = np.floor(t_raw / 0.1) * 0.1
        ev_per_win = pd.Series(tg).value_counts()
        n_1_2_ev = int(((ev_per_win >= 1) & (ev_per_win <= 2)).sum())
        ev_e_sat = int((e_raw >= 65535).sum())
        ev_d_sat = int((d_raw >= 1e6).sum())

        mask = spec9 == code
        y_sub = y9[mask]
        t_sub = df9.loc[mask, "Time_s"].values
        hier_rows.append({
            "Specimen": code,
            "Lithology": rock,
            "Raw_AE_Events": n_raw,
            "Aggregated_0.1s_Windows": n_win_pre,
            "Dropped_Initial_NoB_Windows": int(n_win_pre - mask.sum()),
            "Final_Modeling_Windows": int(mask.sum()),
            "Stage_I": int((y_sub == 0).sum()),
            "Stage_II": int((y_sub == 1).sum()),
            "Stage_III": int((y_sub == 2).sum()),
            "Stage_IV": int((y_sub == 3).sum()),
            "Time_Span_s": round(float(np.max(t_sub) - np.min(t_sub)), 2),
        })
        event_audit_rows.append({
            "Specimen": code,
            "Total_Raw_Events": n_raw,
            "Raw_Events_E_ge_65535": ev_e_sat,
            "Raw_Events_D_ge_1e6": ev_d_sat,
            "Total_NonEmpty_0.1s_Windows": int(len(ev_per_win)),
            "Windows_with_1to2_Events": n_1_2_ev,
            "Windows_with_1to2_Events_Pct": round(100.0 * n_1_2_ev / len(ev_per_win), 2),
            "Median_Events_Per_Window": float(np.median(ev_per_win.values)),
        })

    df_hier = pd.DataFrame(hier_rows)
    total_h = {
        "Specimen": "Total",
        "Lithology": "3 rocks",
        "Raw_AE_Events": int(df_hier["Raw_AE_Events"].sum()),
        "Aggregated_0.1s_Windows": int(df_hier["Aggregated_0.1s_Windows"].sum()),
        "Dropped_Initial_NoB_Windows": int(df_hier["Dropped_Initial_NoB_Windows"].sum()),
        "Final_Modeling_Windows": int(df_hier["Final_Modeling_Windows"].sum()),
        "Stage_I": int(df_hier["Stage_I"].sum()),
        "Stage_II": int(df_hier["Stage_II"].sum()),
        "Stage_III": int(df_hier["Stage_III"].sum()),
        "Stage_IV": int(df_hier["Stage_IV"].sum()),
        "Time_Span_s": np.nan,
    }
    df_hier = pd.concat([df_hier, pd.DataFrame([total_h])], ignore_index=True)
    df_ev_audit = pd.DataFrame(event_audit_rows)

    tr_idx, te_idx = split_train_test(len(df9))
    split_rows = []
    for part_name, idx_arr in [("Train (80%)", tr_idx), ("Test (20%)", te_idx)]:
        for code in ["G1", "S1", "M1", "All"]:
            m = np.ones(len(idx_arr), dtype=bool) if code == "All" else (spec9[idx_arr] == code)
            ys = y9[idx_arr][m]
            split_rows.append({
                "Split": part_name,
                "Specimen": code,
                "Total": int(len(ys)),
                "Stage_I": int((ys == 0).sum()),
                "Stage_II": int((ys == 1).sum()),
                "Stage_III": int((ys == 2).sum()),
                "Stage_IV": int((ys == 3).sum()),
            })
    df_split_cross = pd.DataFrame(split_rows)

    return df_hier, df_ev_audit, df_split_cross


def audit_correlations_and_plots():
    df12_raw = pd.read_excel(DATA_12_PATH, sheet_name="database")
    df9_raw = pd.read_excel(DATA_9_PATH, sheet_name="database")
    diff_idx = np.where(~np.isclose(df9_raw["B"].values, df12_raw["B"].values))[0]
    df_b_diff = pd.DataFrame({
        "Row_Index": diff_idx,
        "Stage_1to4": df9_raw["Stage"].values[diff_idx] + 1,
        "B_in_12feat_raw": df12_raw["B"].values[diff_idx],
        "B_in_9feat_clean": df9_raw["B"].values[diff_idx],
    })

    _, X12, y, _ = load_database(n_features=12, align_clean_b=True)
    _, X9, _, _ = load_database(n_features=9, align_clean_b=True)

    stats_rows = []
    for col in FEATS_12:
        vals = X12[col].values
        stats_rows.append({
            "Feature": col,
            "In_9Feat": col in FEATS_9,
            "Min": float(np.min(vals)),
            "Q25": float(np.percentile(vals, 25)),
            "Median": float(np.median(vals)),
            "Mean": float(np.mean(vals)),
            "Q75": float(np.percentile(vals, 75)),
            "P99": float(np.percentile(vals, 99)),
            "Max": float(np.max(vals)),
            "Std": float(np.std(vals, ddof=1)),
        })
    df_stats = pd.DataFrame(stats_rows)

    corr12_p = X12.corr(method="pearson")
    corr12_s = X12.corr(method="spearman")

    df9_stage = X9.copy()
    df9_stage["Stage"] = y + 1
    corr9_p = df9_stage.corr(method="pearson")
    corr9_s = df9_stage.corr(method="spearman")

    setup_plot_style()
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    mask = np.triu(np.ones_like(corr12_p, dtype=bool), k=1)
    sns.heatmap(
        corr12_p, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1.0, vmax=1.0, center=0.0, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation Coefficient (r)"},
        annot_kws={"size": 8.5}, ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix of 12 Candidate AE Features", pad=12)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    save_figure(fig, OUT_DIR, "Fig2_Correlation_Heatmap_12feat")

    fig, axes = plt.subplots(10, 10, figsize=(13.5, 13.5))
    cols_plot = FEATS_9 + ["Stage"]
    stage_colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728"}
    c_vec = [stage_colors[s] for s in df9_stage["Stage"].values]

    for i, ci in enumerate(cols_plot):
        for j, cj in enumerate(cols_plot):
            ax = axes[i, j]
            if i == j:
                if ci == "Stage":
                    counts = [int((df9_stage["Stage"] == k).sum()) for k in [1, 2, 3, 4]]
                    ax.bar([1, 2, 3, 4], counts, color=[stage_colors[k] for k in [1, 2, 3, 4]], width=0.6)
                    ax.set_xticks([1, 2, 3, 4])
                    ax.set_xticklabels(["I", "II", "III", "IV"], fontsize=7)
                else:
                    ax.hist(df9_stage[ci].values, bins=20, color="#4C72B0", alpha=0.8)
                ax.set_yticks([])
            elif i > j:
                ax.scatter(df9_stage[cj].values, df9_stage[ci].values, s=3, c=c_vec, alpha=0.35, linewidths=0)
                if cj == "Stage":
                    ax.set_xticks([1, 2, 3, 4])
                    ax.set_xticklabels(["I", "II", "III", "IV"], fontsize=7)
                if ci == "Stage":
                    ax.set_yticks([1, 2, 3, 4])
                    ax.set_yticklabels(["I", "II", "III", "IV"], fontsize=7)
            else:
                r_val = corr9_p.loc[ci, cj]
                ax.set_facecolor(plt.cm.RdBu_r((r_val + 1) / 2.0))
                txt_color = "white" if abs(r_val) > 0.55 else "black"
                ax.text(
                    0.5, 0.5, f"{r_val:.2f}", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=txt_color, transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])

            if i < 9:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(cj, fontsize=9, fontweight="bold")
                ax.tick_params(axis="x", labelsize=7, rotation=30)
            if j > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(ci, fontsize=9, fontweight="bold")
                ax.tick_params(axis="y", labelsize=7)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=STAGE_LABELS[k - 1],
                   markerfacecolor=stage_colors[k], markersize=7)
        for k in [1, 2, 3, 4]
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(
        "Scatterplot and Pearson Correlation Matrix of 9 AE Features and Fracture Stages (I-IV)",
        y=1.03, fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    save_figure(fig, OUT_DIR, "Fig3_Scatterplot_Matrix_9feat")

    return df_stats, df_b_diff, corr12_p, corr12_s, corr9_p, corr9_s


def audit_hardware_saturation_fixed_test():
    df12, _, y, spec = load_database(n_features=12, align_clean_b=True)
    X9 = df12[FEATS_9].copy()

    sat_e = df12["E"].values >= 65535.0
    sat_d = df12["D"].values >= 1.0e6
    sat_any = sat_e | sat_d

    audit_rows = []
    for code in ["G1", "S1", "M1", "Total"]:
        m = np.ones(len(df12), dtype=bool) if code == "Total" else (spec == code)
        audit_rows.append({
            "Specimen": code,
            "Total_Windows": int(m.sum()),
            "Win_E_ge_65535": int((m & sat_e).sum()),
            "Win_D_ge_1e6": int((m & sat_d).sum()),
            "Win_Either_Saturated": int((m & sat_any).sum()),
            "Saturated_Pct": round(100.0 * (m & sat_any).sum() / m.sum(), 3),
            "By_Stage_I_II_III_IV": str([int((m & sat_any & (y == k)).sum()) for k in range(4)]),
        })
    df_sat = pd.DataFrame(audit_rows)

    tr_idx, te_idx = split_train_test(len(df12))
    clean_te_mask = ~sat_any[te_idx]

    sens_rows = []
    for mode in ["Original_Unfiltered", "Drop_Saturated_in_Train", "Upper_P99_Winsorize_in_Train"]:
        if mode == "Drop_Saturated_in_Train":
            tr_use = tr_idx[~sat_any[tr_idx]]
            X_tr, y_tr = X9.iloc[tr_use].copy(), y[tr_use]
            X_te, y_te = X9.iloc[te_idx].copy(), y[te_idx]
        elif mode == "Upper_P99_Winsorize_in_Train":
            X_tr, y_tr = X9.iloc[tr_idx].copy(), y[tr_idx]
            X_te, y_te = X9.iloc[te_idx].copy(), y[te_idx]
            upper_caps = X_tr.quantile(0.99)
            X_tr = X_tr.clip(upper=upper_caps, axis=1)
            X_te = X_te.clip(upper=upper_caps, axis=1)
        else:
            X_tr, y_tr = X9.iloc[tr_idx].copy(), y[tr_idx]
            X_te, y_te = X9.iloc[te_idx].copy(), y[te_idx]

        for mname in ["RF", "GBDT"]:
            clf = build_base_model(mname, seed=BASE_SEED, n_jobs=-1)
            clf.fit(X_tr, y_tr)
            yp_all = clf.predict(X_te)
            sens_rows.append({
                "Mode": mode,
                "Model": mname,
                "Train_N": len(y_tr),
                "Full_Test_N": len(y_te),
                "Full_Test_Acc": round(float(accuracy_score(y_te, yp_all)), 4),
                "Full_Test_F1_Macro": round(float(f1_score(y_te, yp_all, average="macro")), 4),
                "Clean_Common_Test_N": int(clean_te_mask.sum()),
                "Clean_Common_Test_Acc": round(float(accuracy_score(y_te[clean_te_mask], yp_all[clean_te_mask])), 4),
                "Clean_Common_Test_F1": round(float(f1_score(y_te[clean_te_mask], yp_all[clean_te_mask], average="macro")), 4),
            })

    df_sens = pd.DataFrame(sens_rows)
    return df_sat, df_sens


def main():
    t0 = time.time()
    df_hier, df_ev_audit, df_split_cross = audit_sample_hierarchy_and_low_event_windows()
    df_stats, df_b_diff, corr12_p, corr12_s, corr9_p, corr9_s = audit_correlations_and_plots()
    df_sat, df_sens = audit_hardware_saturation_fixed_test()

    out_xlsx = OUT_DIR / "main1_data_audit_results.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_hier.to_excel(writer, sheet_name="Sample_Hierarchy", index=False)
        df_split_cross.to_excel(writer, sheet_name="TrainTest_CrossTab", index=False)
        df_ev_audit.to_excel(writer, sheet_name="LowEvent_and_RawSat_Audit", index=False)
        df_stats.to_excel(writer, sheet_name="Database_Stats_12feat", index=False)
        df_b_diff.to_excel(writer, sheet_name="B_Diff_12vs9", index=False)
        corr12_p.to_excel(writer, sheet_name="Corr12_Pearson")
        corr12_s.to_excel(writer, sheet_name="Corr12_Spearman")
        corr9_p.to_excel(writer, sheet_name="Corr9_Stage_Pearson")
        corr9_s.to_excel(writer, sheet_name="Corr9_Stage_Spearman")
        df_sat.to_excel(writer, sheet_name="Window_Saturation_Audit", index=False)
        df_sens.to_excel(writer, sheet_name="Saturation_Sensitivity", index=False)

    print(f"main1 finished in {time.time() - t0:.1f}s -> {out_xlsx}")


if __name__ == "__main__":
    main()
