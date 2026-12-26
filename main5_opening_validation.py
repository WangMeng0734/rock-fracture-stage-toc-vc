import config
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import (
    RESULTS_DIR,
    OPENING_DIR,
    FEATS_9,
    OPENING_SPECS,
    resolve_model_path,
    setup_plot_style,
    save_figure,
)

OUT_DIR = RESULTS_DIR / "main5_opening_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_uniaxial_sync_curves(spec_info: dict) -> dict:
    code = spec_info["code"]
    sync_path = OPENING_DIR / f"{code}_sync.npz"
    if not sync_path.exists():
        raise FileNotFoundError(str(sync_path))
    data = np.load(sync_path)
    t_events = data["t_events"]
    stress_raw_t = data["stress_raw_t"]
    stress_raw_mpa = data["stress_raw_mpa"]
    er_1s = pd.Series(np.floor(t_events).astype(int)).value_counts().sort_index()
    s_1s = pd.Series(stress_raw_mpa, index=np.floor(stress_raw_t).astype(int)).groupby(level=0).mean()
    return {
        "raw_event_rate_1s": er_1s,
        "stress_raw_t": stress_raw_t,
        "stress_raw_mpa": stress_raw_mpa,
        "stress_1s_mean": s_1s,
        "peak_stress_mpa": float(data["peak_stress_mpa"][0]),
        "peak_time_s": float(data["peak_time_s"][0]),
        "total_raw_events": int(data["total_raw_events"][0]),
    }


def load_opening_01s_features(spec_info: dict) -> pd.DataFrame:
    code = spec_info["code"]
    fpath = OPENING_DIR / f"{code}_01s_features.csv"
    if not fpath.exists():
        raise FileNotFoundError(str(fpath))
    return pd.read_csv(fpath)


def predict_opening_specimen_causal(spec_info: dict, model):
    x_max = spec_info["x_max"]
    sync = load_uniaxial_sync_curves(spec_info)

    full_idx = np.arange(0, x_max + 1)
    event_rate = sync["raw_event_rate_1s"].reindex(full_idx).fillna(0.0).values
    stress_1s = sync["stress_1s_mean"].reindex(full_idx).values

    df_01 = load_opening_01s_features(spec_info)
    X_all = df_01[FEATS_9].replace([np.inf, -np.inf], np.nan)
    t_win = pd.to_numeric(df_01["Time_s"], errors="coerce").values
    dt_med = float(np.median(np.diff(np.sort(t_win[np.isfinite(t_win)]))))

    valid_row = X_all.notna().all(axis=1).values & np.isfinite(t_win)
    n_skipped = int((~valid_row).sum())

    X_valid = X_all.loc[valid_row]
    t_valid = t_win[valid_row]
    y_pred_win = model.predict(X_valid)

    sec_int = np.floor(t_valid).astype(int)
    ct = pd.crosstab(sec_int, y_pred_win)
    for k in range(4):
        if k not in ct.columns:
            ct[k] = 0
    ct = ct[[0, 1, 2, 3]].reindex(full_idx, fill_value=0)
    c_mat = ct.values.astype(float)

    b_1s = pd.Series(X_valid["B"].values, index=sec_int).groupby(level=0).mean().reindex(full_idx).values

    df_sec = pd.DataFrame({
        "Time_s": full_idx,
        "Count_I": c_mat[:, 0],
        "Count_II": c_mat[:, 1],
        "Count_III": c_mat[:, 2],
        "Count_IV": c_mat[:, 3],
        "Valid_Win": c_mat.sum(axis=1),
        "Event_Rate": event_rate,
        "Cum_Events": np.cumsum(event_rate),
        "Stress_MPa": stress_1s,
        "b_value_1s": b_1s,
    })
    meta = {
        "Specimen": spec_info["code"],
        "Total_Raw_AE_Events": sync["total_raw_events"],
        "Total_0.1s_Windows": len(df_01),
        "Valid_Predicted_Windows": int(valid_row.sum()),
        "Skipped_MissingFeature_Windows": n_skipped,
        "Median_dt_s": round(dt_med, 4),
        "Max_Win_Per_Sec": int(df_sec["Valid_Win"].max()),
        "Peak_Stress_MPa": round(sync["peak_stress_mpa"], 4),
        "Peak_Time_s": round(sync["peak_time_s"], 2),
        "CCD_First_Damage_s": spec_info["visible_fail_s"],
        "CCD_Slab_Spall_s": spec_info["slab_spall_s"],
    }
    return df_sec, meta, sync


def first_decision_trigger(cond: np.ndarray, time_arr: np.ndarray, min_consec: int, start_t: float = 30.0):
    run = 0
    for i, flag in enumerate(cond):
        if time_arr[i] < start_t:
            run = 0
            continue
        if bool(flag):
            run += 1
            if run >= min_consec:
                return float(time_arr[i])
        else:
            run = 0
    return np.nan


def count_false_episodes(cond: np.ndarray, time_arr: np.ndarray, cutoff_t: float, min_consec: int, start_t: float = 30.0):
    n_ep = 0
    run = 0
    in_ep = False
    for i, flag in enumerate(cond):
        if time_arr[i] < start_t:
            continue
        if time_arr[i] >= cutoff_t:
            break
        if bool(flag):
            run += 1
            if run >= min_consec and not in_ep:
                n_ep += 1
                in_ep = True
        else:
            run = 0
            in_ep = False
    return n_ep


def evaluate_criteria_early_and_baselines(spec_dfs, spec_syncs):
    crit_rows = []
    early_rows = []
    base_rows = []

    for sp in OPENING_SPECS:
        code = sp["code"]
        df = spec_dfs[code]
        sync = spec_syncs[code]
        t = df["Time_s"].values
        tot = df["Valid_Win"].values
        valid = tot > 0
        p4 = np.where(valid, df["Count_IV"].values / np.maximum(tot, 1.0), np.nan)

        sv = df["Stress_MPa"].values
        pk_t = float(sync["peak_time_s"])
        pk_s = float(sync["peak_stress_mpa"])
        vis_t = float(sp["visible_fail_s"])
        spall_t = float(sp["slab_spall_s"])

        half_idx = np.where((t <= pk_t) & (np.nan_to_num(sv, nan=-1.0) >= 0.50 * pk_s))[0]
        early_cutoff_t = float(t[half_idx[0]]) if len(half_idx) > 0 else 0.5 * pk_t

        for theta in [0.40, 0.50, 0.60]:
            for T_sec in [3, 5, 10]:
                cond = (~np.isnan(p4)) & (p4 > theta)
                t_dec = first_decision_trigger(cond, t, T_sec, start_t=30.0)
                n_early = count_false_episodes(cond, t, early_cutoff_t, T_sec, start_t=30.0)
                crit_rows.append({
                    "Specimen": code,
                    "Threshold_Theta": theta,
                    "Sustained_T_s": T_sec,
                    "Decision_Time_s": t_dec,
                    "Early_Trigger_Episodes_Below50pctStress": n_early,
                    "Peak_Stress_MPa": round(pk_s, 4),
                    "Peak_Stress_Time_s": round(pk_t, 2),
                    "Lead_Before_Peak_s": round(pk_t - t_dec, 2) if not np.isnan(t_dec) else np.nan,
                    "CCD_First_Damage_s": vis_t,
                    "Lead_Before_CCD_First_s": round(vis_t - t_dec, 2) if not np.isnan(t_dec) else np.nan,
                    "CCD_Slab_Spall_s": spall_t,
                    "Lead_Before_CCD_Spall_s": round(spall_t - t_dec, 2) if not np.isnan(t_dec) else np.nan,
                })

        early_valid = valid & (t < early_cutoff_t)
        early_p4 = early_valid & (p4 > 0.50)
        ei = np.where(early_p4)[0]
        early_rows.append({
            "Specimen": code,
            "50pct_Stress_Cutoff_s": round(early_cutoff_t, 1),
            "Early_Valid_Seconds": int(early_valid.sum()),
            "Early_Sec_P4_gt_50pct": int(len(ei)),
            "Early_P4_gt_50pct_Pct": round(100.0 * len(ei) / max(1, int(early_valid.sum())), 2),
            "Median_ValidWin_in_Early_P4": round(float(np.median(tot[ei])), 1) if len(ei) else 0.0,
            "Median_EventRate_in_Early_P4": round(float(np.median(df["Event_Rate"].values[ei])), 1) if len(ei) else 0.0,
            "Median_StressRatio_in_Early_P4": round(float(np.nanmedian(sv[ei] / pk_s)), 3) if len(ei) else np.nan,
        })

        er = df["Event_Rate"].values
        cum_e = df["Cum_Events"].values
        b_arr = df["b_value_1s"].values
        n_t = len(t)

        er_cond = np.zeros(n_t, dtype=bool)
        for i in range(30, n_t):
            h = er[i - 30 : i]
            er_cond[i] = er[i] > max(5.0, float(np.mean(h) + 3.0 * np.std(h)))

        cum_cond = np.zeros(n_t, dtype=bool)
        for i in range(30, n_t):
            loc_s = (cum_e[i] - cum_e[i - 10]) / 10.0
            glb_s = cum_e[i] / max(1.0, float(t[i]))
            cum_cond[i] = (glb_s > 0) and (loc_s > 3.0 * glb_s) and (loc_s > 5.0)

        b_cond = np.zeros(n_t, dtype=bool)
        for i in range(30, n_t):
            if np.isnan(b_arr[i]):
                continue
            hb = b_arr[:i]
            hb = hb[~np.isnan(hb)]
            if len(hb) >= 10:
                thr_b = min(0.75, float(np.mean(hb) - 1.5 * np.std(hb)))
                b_cond[i] = b_arr[i] < thr_b

        ml_cond = (~np.isnan(p4)) & (p4 > 0.50)

        methods = [
            ("Traditional: AE Event-Rate Surge (mean+3SD)", er_cond),
            ("Traditional: Cumulative AE Accel (3x slope)", cum_cond),
            ("Traditional: b-Value Drop (<min(0.75, mean-1.5SD))", b_cond),
            ("Proposed: TOC-VC Stage IV Dominance (P>0.50)", ml_cond),
        ]

        for T_sec in [3, 5, 10]:
            for m_label, cond_arr in methods:
                t_dec = first_decision_trigger(cond_arr, t, T_sec, start_t=30.0)
                n_early = count_false_episodes(cond_arr, t, early_cutoff_t, T_sec, start_t=30.0)
                triggered_before_peak = (not np.isnan(t_dec)) and (t_dec <= pk_t)
                triggered_before_ccd1 = (not np.isnan(t_dec)) and (t_dec <= vis_t)
                triggered_before_spall = (not np.isnan(t_dec)) and (t_dec <= spall_t)
                base_rows.append({
                    "Specimen": code,
                    "Sustained_T_s": T_sec,
                    "Method": m_label,
                    "First_Decision_Time_s": t_dec,
                    "Triggered_Before_Peak": triggered_before_peak,
                    "Triggered_Before_CCD_First": triggered_before_ccd1,
                    "Triggered_Before_CCD_Spall": triggered_before_spall,
                    "Early_Triggers_Below50pctStress": n_early,
                    "Peak_Time_s": round(pk_t, 2),
                    "Lead_Before_Peak_s": round(pk_t - t_dec, 2) if not np.isnan(t_dec) else np.nan,
                    "CCD_First_Damage_s": vis_t,
                    "Lead_Before_CCD_First_s": round(vis_t - t_dec, 2) if not np.isnan(t_dec) else np.nan,
                    "CCD_Slab_Spall_s": spall_t,
                    "Lead_Before_CCD_Spall_s": round(spall_t - t_dec, 2) if not np.isnan(t_dec) else np.nan,
                })

    return pd.DataFrame(crit_rows), pd.DataFrame(early_rows), pd.DataFrame(base_rows)


def plot_opening_evolution(spec_dfs, spec_syncs):
    setup_plot_style()
    fig, axes = plt.subplots(3, 2, figsize=(12.8, 10.5))

    for ax, sp in zip(axes.ravel(), OPENING_SPECS):
        code = sp["code"]
        df = spec_dfs[code]
        sync = spec_syncs[code]
        t = df["Time_s"].values
        tot = df["Valid_Win"].values
        p4 = np.where(tot > 0, 100.0 * df["Count_IV"].values / np.maximum(tot, 1.0), np.nan)

        ax.plot(t, p4, color="#d62728", linewidth=1.0, alpha=0.50, label="1-s Stage IV Prop. (%)")
        p4_ma5 = pd.Series(p4).rolling(5, min_periods=5).mean().values
        ax.plot(t, p4_ma5, color="#8b0000", linewidth=1.7, label="5-s Causal Mean")
        ax.axhline(50.0, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.8)

        ax.axvline(sp["visible_fail_s"], color="#2ca02c", linestyle="-.", linewidth=1.3, label="CCD 1st Damage")
        ax.axvline(sp["slab_spall_s"], color="#9467bd", linestyle="--", linewidth=1.3, label="CCD Slab Spalling")

        ax.set_ylim(0, 105)
        ax.set_xlim(0, sp["x_max"])
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Stage IV Proportion (%)", color="#8b0000")
        ax.tick_params(axis="y", labelcolor="#8b0000")

        ax2 = ax.twinx()
        ax2.plot(sync["stress_raw_t"], sync["stress_raw_mpa"], color="#1f77b4", linewidth=1.3, alpha=0.85)
        ax2.set_ylabel("Stress (MPa)", color="#1f77b4")
        ax2.tick_params(axis="y", labelcolor="#1f77b4")

        ax.set_title(
            f"{code} ({sp['rock']}, {sp['shape']} - Peak {sync['peak_stress_mpa']:.2f} MPa @ {sync['peak_time_s']:.1f} s)",
            fontsize=10.0, fontweight="bold",
        )
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    save_figure(fig, OUT_DIR, "Fig10_Opening_StageIV_Causal")


def main():
    t0 = time.time()
    model_path = resolve_model_path()
    if not model_path.exists():
        raise FileNotFoundError(str(model_path))
    model = joblib.load(model_path)

    spec_dfs = {}
    spec_syncs = {}
    meta_rows = []
    for sp in OPENING_SPECS:
        df_s, m, sync = predict_opening_specimen_causal(sp, model)
        spec_dfs[sp["code"]] = df_s
        spec_syncs[sp["code"]] = sync
        meta_rows.append(m)

    df_meta = pd.DataFrame(meta_rows)
    df_crit, df_early, df_base = evaluate_criteria_early_and_baselines(spec_dfs, spec_syncs)
    plot_opening_evolution(spec_dfs, spec_syncs)

    out_xlsx = OUT_DIR / "main5_opening_validation_results.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_meta.to_excel(writer, sheet_name="Scale_0.1s_Audit", index=False)
        df_crit.to_excel(writer, sheet_name="Dominance_Criteria_Grid", index=False)
        df_early.to_excel(writer, sheet_name="Early_StageIV_Audit", index=False)
        df_base.to_excel(writer, sheet_name="Traditional_AE_Baselines", index=False)

    print(f"main5 finished in {time.time() - t0:.1f}s -> {out_xlsx}")


if __name__ == "__main__":
    main()
