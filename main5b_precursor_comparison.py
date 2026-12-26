import config
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import (
    RESULTS_DIR,
    OPENING_DIR,
    FEATS_9,
    resolve_model_path,
)

OUT_DIR = RESULTS_DIR / "main5b_precursor_comparison"
FIG_DIR = OUT_DIR / "figures"

UNIAXIAL_SPECS = [
    {
        "idx": 1, "code": "G-C", "rock": "Granite", "shape": "Circular",
        "x_max": 520, "peak_stress_ref_mpa": 101.5852, "peak_time_ref_s": 508.1,
        "t_vis": 376.2, "t_ej": 376.2, "t_spall": 417.0,
    },
    {
        "idx": 2, "code": "S-C", "rock": "Sandstone", "shape": "Circular",
        "x_max": 360, "peak_stress_ref_mpa": 70.6652, "peak_time_ref_s": 351.5,
        "t_vis": 301.3, "t_ej": 301.3, "t_spall": 315.1,
    },
    {
        "idx": 3, "code": "G-R", "rock": "Granite", "shape": "Rectangular",
        "x_max": 500, "peak_stress_ref_mpa": 95.6621, "peak_time_ref_s": 478.4,
        "t_vis": 461.3, "t_ej": 461.3, "t_spall": 468.7,
    },
    {
        "idx": 4, "code": "S-R", "rock": "Sandstone", "shape": "Rectangular",
        "x_max": 340, "peak_stress_ref_mpa": 61.5362, "peak_time_ref_s": 307.8,
        "t_vis": 249.0, "t_ej": 249.0, "t_spall": 269.9,
    },
    {
        "idx": 5, "code": "G-D", "rock": "Granite", "shape": "D-shaped",
        "x_max": 450, "peak_stress_ref_mpa": 86.5191, "peak_time_ref_s": 432.5,
        "t_vis": 376.2, "t_ej": 376.2, "t_spall": 400.1,
    },
    {
        "idx": 6, "code": "S-D", "rock": "Sandstone", "shape": "D-shaped",
        "x_max": 350, "peak_stress_ref_mpa": 65.5102, "peak_time_ref_s": 327.6,
        "t_vis": 309.9, "t_ej": 319.7, "t_spall": 322.9,
    },
]

ANALYSIS_CONFIG = {
    "online_start_sec_idx": 30,
    "retrospective_traditional": {
        "start_s": 30,
        "er_smooth_w": 5,
        "er_3regime_min_seg": 15,
        "er_3regime_min_ratio": 1.8,
        "er_deriv_sustain": 3,
        "er_sustained_sustain": 5,
        "cum_kneedle_min_prominence": 0.05,
        "cum_pwlin_min_seg": 20,
        "cum_slope_local_w": 10,
        "cum_slope_mults": [2.0, 3.0],
        "b_smooth_w": 5,
        "b_min_n3s_median": 20,
        "b_drop_min_delta": 0.30,
        "b_drop_min_dur": 5,
        "b_deriv_w": 10,
        "b_deriv_sustain": 5,
        "b_deriv_min_net_drop": 0.25,
    },
    "online_traditional_controls": {
        "T_grid": [3, 5, 10],
        "er_lookback": 30,
        "er_k_grid": [2.0, 2.5, 3.0],
        "er_min_floor": 5.0,
        "cum_local_w": 10,
        "cum_mult_grid": [2.0, 3.0, 4.0],
        "cum_min_floor": 5.0,
        "b_k_grid": [1.0, 1.5, 2.0],
        "b_cap_values": [0.75, None],
        "b_min_hist": 10,
    },
    "toc_vc_online": {
        "group_A_hard_theta_grid": [0.40, 0.50, 0.60],
        "group_A_T_grid": [3, 5, 10],
        "group_A_min_valid_win_grid": [1, 3, 5, 8],
        "group_B_soft_theta_grid": [0.50, 0.60, 0.65, 0.70, 0.75, 0.80],
        "group_B_T_grid": [3, 5, 10],
        "group_B_ma_windows": [5, 10, 15],
        "group_B_ma_thetas": [0.50, 0.60, 0.70, 0.75],
        "group_B_zscore_k_grid": [1.5, 2.0, 2.5],
        "group_B_zscore_floor": 0.50,
        "group_B_slope_rise_min": 0.25,
        "group_B_slope_ma_floor": 0.45,
        "group_B_cusum_drifts": [0.15, 0.20],
        "group_B_cusum_h_grid": [1.5, 2.0, 2.5, 3.0],
        "group_C_I_theta_grid": [0.50, 0.60, 0.70, 0.75],
        "group_C_I_denom_floors": [0.50, 0.60],
        "group_C_D_delta_grid": [0.00, 0.20, 0.40, 0.50],
        "group_C_D_denom_floor": 0.50,
        "group_C_T_grid": [3, 5, 10],
        "group_D_min_episode_len": 3,
    },
}


def online_first_confirm(cond: np.ndarray, sec_idx: np.ndarray, min_consec: int, start_s: int = 30) -> float:
    run = 0
    for i in range(len(sec_idx)):
        s = int(sec_idx[i])
        if s < start_s:
            run = 0
            continue
        if bool(cond[i]):
            run += 1
            if run >= min_consec:
                return float(s + 1.0)
        else:
            run = 0
    return np.nan


def online_count_low_stress_episodes(
    cond: np.ndarray,
    sec_idx: np.ndarray,
    cutoff_t_50pct: float,
    min_consec: int,
    start_s: int = 30,
) -> int:
    n_ep = 0
    run = 0
    in_ep = False
    for i in range(len(sec_idx)):
        s = int(sec_idx[i])
        t_end = float(s + 1.0)
        if s < start_s:
            run = 0
            in_ep = False
            continue
        if t_end >= cutoff_t_50pct:
            break
        if bool(cond[i]):
            run += 1
            if run >= min_consec and not in_ep:
                n_ep += 1
                in_ep = True
        else:
            run = 0
            in_ep = False
    return int(n_ep)


def compute_online_cum_slope_cond(
    cum_events: np.ndarray,
    sec_idx: np.ndarray,
    mult: float,
    local_w: int = 10,
    min_floor: float = 5.0,
    start_s: int = 30,
) -> np.ndarray:
    n = len(sec_idx)
    cond = np.zeros(n, dtype=bool)
    for i in range(n):
        s = int(sec_idx[i])
        if s < start_s or i < local_w:
            continue
        loc_s = (float(cum_events[i]) - float(cum_events[i - local_w])) / float(local_w)
        t_end = float(s + 1.0)
        glb_s = float(cum_events[i]) / t_end
        cond[i] = (glb_s > 0.0) and (loc_s > mult * glb_s) and (loc_s > min_floor)
    return cond


def load_uniaxial_specimen_bundle(spec_info: dict, model):
    code = spec_info["code"]
    sync_path = OPENING_DIR / f"{code}_sync.npz"
    if not sync_path.exists():
        raise FileNotFoundError(str(sync_path))
    data = np.load(sync_path)
    raw_payload = {
        "t_events": data["t_events"],
        "amp_min_db": float(data["amp_min_db"][0]),
        "amp_max_db": float(data["amp_max_db"][0]),
        "thr_min_db": float(data["thr_min_db"][0]),
        "thr_max_db": float(data["thr_max_db"][0]),
        "stress_raw_t": data["stress_raw_t"],
        "stress_raw_mpa": data["stress_raw_mpa"],
        "peak_stress_mpa": float(data["peak_stress_mpa"][0]),
        "peak_time_s": float(data["peak_time_s"][0]),
        "total_raw_events": int(data["total_raw_events"][0]),
    }

    assert abs(raw_payload["peak_stress_mpa"] - spec_info["peak_stress_ref_mpa"]) < 0.01
    assert abs(raw_payload["peak_time_s"] - spec_info["peak_time_ref_s"]) < 0.15

    feat_path = OPENING_DIR / f"{code}_01s_features.csv"
    df_01 = pd.read_csv(feat_path)
    assert list(df_01.columns[:9]) == FEATS_9

    X_all = df_01[FEATS_9].replace([np.inf, -np.inf], np.nan)
    t_win = pd.to_numeric(df_01["Time_s"], errors="coerce").values

    t_ev = raw_payload["t_events"]
    tg_win = np.floor(t_win / 0.1) * 0.1
    valid_t = np.isfinite(tg_win)
    n3s_win = np.full(len(t_win), np.nan, dtype=float)
    r_idx = np.searchsorted(t_ev, tg_win[valid_t], side="right")
    l_idx = np.searchsorted(t_ev, tg_win[valid_t] - 3.0, side="left")
    n3s_win[valid_t] = (r_idx - l_idx).astype(float)

    valid_row = X_all.notna().all(axis=1).values & np.isfinite(t_win)
    X_valid = X_all.loc[valid_row]
    t_valid = t_win[valid_row]

    assert list(model.classes_) == [0, 1, 2, 3]
    proba_valid = model.predict_proba(X_valid)
    pred_valid = model.classes_[np.argmax(proba_valid, axis=1)]

    x_max = spec_info["x_max"]
    full_s = np.arange(0, x_max + 1, dtype=int)

    ev_sec = np.floor(t_ev).astype(int)
    er_1s = pd.Series(ev_sec).value_counts().sort_index().reindex(full_s, fill_value=0).values.astype(float)
    cum_1s = np.cumsum(er_1s)

    s_t = raw_payload["stress_raw_t"]
    s_v = raw_payload["stress_raw_mpa"]
    stress_1s_mean = pd.Series(s_v, index=np.floor(s_t).astype(int)).groupby(level=0).mean().reindex(full_s).values
    stress_1s_end = pd.Series(s_v, index=np.floor(s_t).astype(int)).groupby(level=0).last().reindex(full_s).values

    sec_valid = np.floor(t_valid).astype(int)
    ct = pd.crosstab(sec_valid, pred_valid)
    for k in range(4):
        if k not in ct.columns:
            ct[k] = 0
    ct = ct[[0, 1, 2, 3]].reindex(full_s, fill_value=0)
    c_mat = ct.values.astype(float)
    valid_win = c_mat.sum(axis=1)

    df_p = pd.DataFrame(proba_valid, columns=["SoftP1", "SoftP2", "SoftP3", "SoftP4"])
    df_p["sec"] = sec_valid
    soft_1s = df_p.groupby("sec")[["SoftP1", "SoftP2", "SoftP3", "SoftP4"]].mean().reindex(full_s)

    df_feat_v = X_valid.copy()
    df_feat_v["sec"] = sec_valid
    df_feat_v["N3s"] = n3s_win[valid_row]
    feat_1s = df_feat_v.groupby("sec")[FEATS_9 + ["N3s"]].mean().reindex(full_s)
    n3s_min_1s = df_feat_v.groupby("sec")["N3s"].min().reindex(full_s).values
    n3s_med_1s = df_feat_v.groupby("sec")["N3s"].median().reindex(full_s).values

    sec_all = np.floor(t_win[np.isfinite(t_win)]).astype(int)
    total_01s_win_1s = pd.Series(sec_all).value_counts().reindex(full_s, fill_value=0).values.astype(float)

    hard_p4 = np.where(valid_win > 0, c_mat[:, 3] / np.maximum(valid_win, 1.0), np.nan)
    sp3 = soft_1s["SoftP3"].values
    sp4 = soft_1s["SoftP4"].values
    p34 = sp3 + sp4
    idx_I_raw = np.where((valid_win > 0) & np.isfinite(p34) & (p34 > 1e-9), sp4 / np.maximum(p34, 1e-9), np.nan)
    idx_I_gated = np.where((valid_win > 0) & np.isfinite(p34) & (p34 >= 0.50), sp4 / np.maximum(p34, 1e-9), np.nan)
    idx_D = np.where((valid_win > 0) & np.isfinite(sp4) & np.isfinite(sp3), sp4 - sp3, np.nan)

    sp4_ser = pd.Series(sp4)
    ma5 = sp4_ser.rolling(5, min_periods=3).mean().values
    ma10 = sp4_ser.rolling(10, min_periods=5).mean().values
    ma15 = sp4_ser.rolling(15, min_periods=8).mean().values

    pk_s = raw_payload["peak_stress_mpa"]
    pk_t = raw_payload["peak_time_s"]
    stress_ratio_pct = 100.0 * stress_1s_mean / pk_s

    df_sec = pd.DataFrame({
        "Sec_Start_s": full_s,
        "Sec_End_s": full_s + 1.0,
        "Total_01s_Win": total_01s_win_1s.astype(int),
        "Valid_Win": valid_win.astype(int),
        "Coverage_01s": valid_win / 10.0,
        "Count_I": c_mat[:, 0].astype(int),
        "Count_II": c_mat[:, 1].astype(int),
        "Count_III": c_mat[:, 2].astype(int),
        "Count_IV": c_mat[:, 3].astype(int),
        "HardP4": hard_p4,
        "SoftP1": soft_1s["SoftP1"].values,
        "SoftP2": soft_1s["SoftP2"].values,
        "SoftP3": sp3,
        "SoftP4": sp4,
        "SoftP3_plus_P4": p34,
        "SoftP4_MA5_Causal": ma5,
        "SoftP4_MA10_Causal": ma10,
        "SoftP4_MA15_Causal": ma15,
        "Index_I_Raw": idx_I_raw,
        "Index_I_Gated50": idx_I_gated,
        "Index_D_P4minusP3": idx_D,
        "Event_Rate": er_1s,
        "Cum_Events": cum_1s,
        "b_value_1s": feat_1s["B"].values,
        "N3s_Median": n3s_med_1s,
        "N3s_Min": n3s_min_1s,
        "Stress_1s_Mean_MPa": stress_1s_mean,
        "Stress_1s_End_MPa": stress_1s_end,
        "Stress_Ratio_Pct": stress_ratio_pct,
    })
    for col in FEATS_9:
        df_sec[f"Feat_{col}"] = feat_1s[col].values

    half_idx = np.where((full_s <= pk_t) & (np.nan_to_num(stress_1s_mean, nan=-1.0) >= 0.50 * pk_s))[0]
    t_50pct_stress = float(full_s[half_idx[0]] + 1.0) if len(half_idx) > 0 else 0.5 * pk_t

    meta = {
        "Specimen": code,
        "Rock": spec_info["rock"],
        "Shape": spec_info["shape"],
        "Total_Raw_Events": raw_payload["total_raw_events"],
        "Amp_Min_dB": raw_payload["amp_min_db"],
        "Amp_Max_dB": raw_payload["amp_max_db"],
        "Thr_Min_dB": raw_payload["thr_min_db"],
        "Thr_Max_dB": raw_payload["thr_max_db"],
        "Total_01s_Rows": len(df_01),
        "Valid_Pred_01s_Rows": int(valid_row.sum()),
        "Skipped_Missing_Rows": int((~valid_row).sum()),
        "Peak_Stress_MPa": round(pk_s, 4),
        "Peak_Time_s": round(pk_t, 2),
        "T_50pct_Stress_s": round(t_50pct_stress, 1),
        "CCD_Visible_s": spec_info["t_vis"],
        "CCD_Ejection_s": spec_info["t_ej"],
        "CCD_Spall_s": spec_info["t_spall"],
    }
    return df_sec, raw_payload, meta


def exact_k_segment_l2(y: np.ndarray, k_segments: int, min_len: int = 15):
    n = len(y)
    if n < k_segments * min_len:
        return None, np.inf
    ps1 = np.concatenate([[0.0], np.cumsum(y)])
    ps2 = np.concatenate([[0.0], np.cumsum(y * y)])

    def seg_sse(a, b):
        L = b - a
        s1 = ps1[b] - ps1[a]
        s2 = ps2[b] - ps2[a]
        return max(0.0, s2 - (s1 * s1) / L)

    dp = np.full((k_segments + 1, n + 1), np.inf)
    prev = np.full((k_segments + 1, n + 1), -1, dtype=int)
    for j in range(min_len, n + 1):
        dp[1, j] = seg_sse(0, j)
        prev[1, j] = 0
    for m in range(2, k_segments + 1):
        for j in range(m * min_len, n + 1):
            i_lo = (m - 1) * min_len
            i_hi = j - min_len
            i_arr = np.arange(i_lo, i_hi + 1)
            L_arr = j - i_arr
            s1_arr = ps1[j] - ps1[i_arr]
            s2_arr = ps2[j] - ps2[i_arr]
            sse_seg = np.maximum(0.0, s2_arr - (s1_arr * s1_arr) / L_arr)
            cand = dp[m - 1, i_arr] + sse_seg
            best_pos = int(np.argmin(cand))
            dp[m, j] = float(cand[best_pos])
            prev[m, j] = int(i_arr[best_pos])

    bps = []
    cur = n
    for m in range(k_segments, 1, -1):
        p = int(prev[m, cur])
        bps.append(p)
        cur = p
    bps.reverse()
    return bps, float(dp[k_segments, n])


def fit_continuous_2seg_pwlin(x: np.ndarray, y: np.ndarray, min_seg: int = 20):
    n = len(x)
    if n < 2 * min_seg + 1:
        return None
    A1 = np.column_stack([np.ones(n), x])
    coef1, _, _, _ = np.linalg.lstsq(A1, y, rcond=None)
    sse1 = float(np.sum((y - A1 @ coef1) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2)) + 1e-12

    best = None
    for k in range(min_seg, n - min_seg):
        xk = x[k]
        hinge = np.maximum(0.0, x - xk)
        A2 = np.column_stack([np.ones(n), x, hinge])
        coef2, _, _, _ = np.linalg.lstsq(A2, y, rcond=None)
        pred = A2 @ coef2
        sse2 = float(np.sum((y - pred) ** 2))
        if best is None or sse2 < best["sse"]:
            b1 = float(coef2[1])
            b2 = float(coef2[1] + coef2[2])
            r2_1 = 1.0 - sse1 / sst
            r2_2 = 1.0 - sse2 / sst
            best = {
                "idx": k, "x_knot": float(xk), "b1": b1, "b2": b2,
                "sse": sse2, "sse_single": sse1,
                "r2_single": r2_1, "r2_pwlin": r2_2, "delta_r2": r2_2 - r2_1,
            }
    return best


def extract_retrospective_traditional(df_sec: pd.DataFrame, meta: dict):
    cfg = ANALYSIS_CONFIG["retrospective_traditional"]
    code = meta["Specimen"]
    pk_t = meta["Peak_Time_s"]

    s_last_full = int(np.floor(pk_t)) - 1
    s_floor_pk = int(np.floor(pk_t))

    pre_rate = df_sec[df_sec["Sec_Start_s"] <= s_last_full].copy().reset_index(drop=True)
    pre_cum = df_sec[df_sec["Sec_Start_s"] <= s_floor_pk].copy().reset_index(drop=True)

    t_r = pre_rate["Sec_Start_s"].values.astype(float)
    er = pre_rate["Event_Rate"].values.astype(float)
    bv = pre_rate["b_value_1s"].values.astype(float)
    n3s = pre_rate["N3s_Median"].values.astype(float)

    t_c = pre_cum["Sec_Start_s"].values.astype(float)
    cum = pre_cum["Cum_Events"].values.astype(float)

    rows = []
    er_s5 = pd.Series(er).rolling(cfg["er_smooth_w"], center=True, min_periods=1).mean().values
    m30 = t_r >= cfg["start_s"]

    bps3, sse3 = exact_k_segment_l2(er, k_segments=3, min_len=cfg["er_3regime_min_seg"])
    sse1_er = float(np.sum((er - er.mean()) ** 2))
    er_r1_t = np.nan
    er_r1_sig = ""
    if bps3 is not None:
        cp1, cp2 = bps3
        mu1 = float(er[:cp1].mean())
        mu2 = float(er[cp1:cp2].mean())
        mu3 = float(er[cp2:].mean())
        ratio_32 = mu3 / max(mu2, 1e-6)
        r2_3 = 1.0 - sse3 / max(sse1_er, 1e-9)
        if mu3 > mu2 and ratio_32 >= cfg["er_3regime_min_ratio"]:
            er_r1_t = float(t_r[cp2])
        er_r1_sig = f"cp1={cp1}s, cp2={cp2}s, mu=({mu1:.1f}, {mu2:.1f}, {mu3:.1f})/s, ratio3/2={ratio_32:.2f}, R2={r2_3:.3f}"
    rows.append({
        "Specimen": code, "Parameter": "Event_Rate", "Method_ID": "ER_R1_Exact3Regime_CP",
        "Category": "Retrospective_PrePeak", "Is_Primary": True,
        "Time_s": er_r1_t, "Time_End_or_Extremum_s": float(t_r[int(np.argmax(er_s5[m30])) + int(np.where(m30)[0][0])]),
        "Significance_Metric": er_r1_sig,
        "Selection_Rule": "Exact 3-segment L2 DP changepoint on pre-peak ER(0..t_p); 2nd breakpoint if mu3/mu2 >= 1.8.",
    })

    er_30 = er[m30]
    t_30 = t_r[m30]
    bps2, sse2 = exact_k_segment_l2(er_30, k_segments=2, min_len=cfg["er_3regime_min_seg"])
    sse1_30 = float(np.sum((er_30 - er_30.mean()) ** 2))
    er_r2_t = np.nan
    er_r2_sig = ""
    if bps2 is not None:
        cp = bps2[0]
        mL, mR = float(er_30[:cp].mean()), float(er_30[cp:].mean())
        rat = mR / max(mL, 1e-6)
        r2_2 = 1.0 - sse2 / max(sse1_30, 1e-9)
        if mR > mL and rat >= cfg["er_3regime_min_ratio"]:
            er_r2_t = float(t_30[cp])
        er_r2_sig = f"cp={t_30[cp]:.0f}s, muL={mL:.1f}, muR={mR:.1f}/s, ratio={rat:.2f}, R2={r2_2:.3f}"
    rows.append({
        "Specimen": code, "Parameter": "Event_Rate", "Method_ID": "ER_R2_Exact2Regime_After30s",
        "Category": "Retrospective_PrePeak", "Is_Primary": False,
        "Time_s": er_r2_t, "Time_End_or_Extremum_s": np.nan,
        "Significance_Metric": er_r2_sig,
        "Selection_Rule": "Exact 2-segment L2 DP changepoint on ER(t>=30s..t_p) requiring muR/muL >= 1.8.",
    })

    der = np.gradient(er_s5)
    der_30 = der[m30]
    med_d = float(np.median(der_30))
    mad_d = float(np.median(np.abs(der_30 - med_d))) + 1e-6
    thr_d = med_d + 3.0 * 1.4826 * mad_d
    er_quiet_med = float(np.median(er_30))
    cond_der = m30 & (der > thr_d) & (er_s5 > max(20.0, 1.5 * er_quiet_med))
    er_der_cands = []
    i = 0
    while i < len(t_r):
        if cond_der[i]:
            j = i
            while j < len(t_r) and cond_der[j]:
                j += 1
            if j - i >= cfg["er_deriv_sustain"]:
                post_mean = float(er_s5[j : min(len(er_s5), j + 10)].mean()) if j < len(er_s5) else float(er_s5[i:j].mean())
                sustained_ok = post_mean > max(20.0, 1.5 * er_quiet_med)
                er_der_cands.append((float(t_r[i]), float(t_r[j - 1]), j - i, float(er_s5[j - 1] - er_s5[i]), sustained_ok))
            i = j
        else:
            i += 1
    sustained_cands = [c for c in er_der_cands if c[4]]
    er_r3_t = sustained_cands[0][0] if sustained_cands else (er_der_cands[0][0] if er_der_cands else np.nan)
    er_r3_sig = f"thr_dER={thr_d:.2f}/s2, quiet_med={er_quiet_med:.1f}/s, n_cands={len(er_der_cands)}"
    rows.append({
        "Specimen": code, "Parameter": "Event_Rate", "Method_ID": "ER_R3_SmoothedDeriv_Sustained",
        "Category": "Retrospective_PrePeak", "Is_Primary": False,
        "Time_s": er_r3_t, "Time_End_or_Extremum_s": np.nan,
        "Significance_Metric": er_r3_sig,
        "Selection_Rule": "5-s smoothed dER/dt > median+3*1.4826*MAD & ER_s5 > max(20, 1.5*median) sustained >=3s with post-10s persistence.",
    })

    er_mu_30, er_sd_30 = float(er_30.mean()), float(er_30.std())
    cond_er4 = m30 & (er_s5 > er_mu_30 + 2.0 * er_sd_30)
    er_r4_t = np.nan
    run = 0
    for idx_i in range(len(t_r)):
        if cond_er4[idx_i]:
            run += 1
            if run >= cfg["er_sustained_sustain"]:
                er_r4_t = float(t_r[idx_i - cfg["er_sustained_sustain"] + 1])
                break
        else:
            run = 0
    rows.append({
        "Specimen": code, "Parameter": "Event_Rate", "Method_ID": "ER_R4_PrePeak_MeanPlus2SD_5s",
        "Category": "Retrospective_PrePeak", "Is_Primary": False,
        "Time_s": er_r4_t, "Time_End_or_Extremum_s": np.nan,
        "Significance_Metric": f"mean30={er_mu_30:.1f}, sd30={er_sd_30:.1f}, thr={er_mu_30 + 2 * er_sd_30:.1f}/s",
        "Selection_Rule": "Onset of first >=5s run where 5-s smoothed ER > pre-peak mean(>=30s) + 2*SD.",
    })

    x_n = t_c / max(t_c[-1], 1.0)
    y_n = cum / max(cum[-1], 1.0)
    diff_kn = x_n - y_n
    kn_idx = int(np.argmax(diff_kn))
    kn_prom = float(diff_kn[kn_idx])
    kn_t = float(t_c[kn_idx]) if kn_prom >= cfg["cum_kneedle_min_prominence"] else np.nan
    rows.append({
        "Specimen": code, "Parameter": "Cumulative_AE", "Method_ID": "CumAE_R1_Kneedle",
        "Category": "Retrospective_PrePeak", "Is_Primary": True,
        "Time_s": kn_t, "Time_End_or_Extremum_s": np.nan,
        "Significance_Metric": f"prominence={kn_prom:.4f}, cum_at_knee={cum[kn_idx]:,.0f}/{cum[-1]:,.0f}",
        "Selection_Rule": "Kneedle knee maximizing (t/t_p - CumAE/CumAE_max) on pre-peak curve [0, floor(t_p)].",
    })

    pw_all = fit_continuous_2seg_pwlin(t_c, cum, min_seg=cfg["cum_pwlin_min_seg"])
    pw_t = pw_all["x_knot"] if (pw_all and pw_all["b2"] > pw_all["b1"]) else np.nan
    pw_sig = (
        f"knot={pw_all['x_knot']:.0f}s, b1={pw_all['b1']:.1f}/s, b2={pw_all['b2']:.1f}/s, "
        f"R2={pw_all['r2_single']:.4f}->{pw_all['r2_pwlin']:.4f}"
        if pw_all else "failed"
    )
    rows.append({
        "Specimen": code, "Parameter": "Cumulative_AE", "Method_ID": "CumAE_R2_PiecewiseLinear_Full",
        "Category": "Retrospective_PrePeak", "Is_Primary": False,
        "Time_s": pw_t, "Time_End_or_Extremum_s": np.nan,
        "Significance_Metric": pw_sig,
        "Selection_Rule": "Continuous 2-segment broken-stick OLS regression on CumAE(0..t_p) with b2 > b1.",
    })

    m30_c = t_c >= cfg["start_s"]
    pw_30 = fit_continuous_2seg_pwlin(t_c[m30_c], cum[m30_c], min_seg=cfg["cum_pwlin_min_seg"])
    pw30_t = pw_30["x_knot"] if (pw_30 and pw_30["b2"] > pw_30["b1"]) else np.nan
    pw30_sig = (
        f"knot={pw_30['x_knot']:.0f}s, b1={pw_30['b1']:.1f}/s, b2={pw_30['b2']:.1f}/s, "
        f"R2={pw_30['r2_single']:.4f}->{pw_30['r2_pwlin']:.4f}"
        if pw_30 else "failed"
    )
    rows.append({
        "Specimen": code, "Parameter": "Cumulative_AE", "Method_ID": "CumAE_R2b_PiecewiseLinear_After30s",
        "Category": "Retrospective_PrePeak", "Is_Primary": False,
        "Time_s": pw30_t, "Time_End_or_Extremum_s": np.nan,
        "Significance_Metric": pw30_sig,
        "Selection_Rule": "Continuous 2-segment broken-stick OLS regression on CumAE(30s..t_p) with b2 > b1.",
    })

    glb_pre_slope = float(cum[-1] / max(t_c[-1] + 1.0, 1.0))
    loc10 = np.full_like(cum, np.nan)
    loc10[10:] = (cum[10:] - cum[:-10]) / 10.0
    for mult in cfg["cum_slope_mults"]:
        cond_cm = (t_c >= cfg["start_s"]) & np.isfinite(loc10) & (loc10 > mult * glb_pre_slope) & (loc10 > 5.0)
        onset_cm = np.nan
        run = 0
        for idx_i in range(len(t_c)):
            if cond_cm[idx_i]:
                run += 1
                if run >= 5:
                    onset_cm = float(t_c[idx_i - 5 + 1])
                    break
            else:
                run = 0
        rows.append({
            "Specimen": code, "Parameter": "Cumulative_AE", "Method_ID": f"CumAE_R3_LocalSlope_{int(mult)}xGlobal",
            "Category": "Retrospective_PrePeak", "Is_Primary": False,
            "Time_s": onset_cm, "Time_End_or_Extremum_s": np.nan,
            "Significance_Metric": f"global_pre_slope={glb_pre_slope:.1f}/s, thr={mult * glb_pre_slope:.1f}/s",
            "Selection_Rule": f"Onset of first >=5s run where 10-s local CumAE slope > {mult:.0f}x pre-peak average slope (t>=30s).",
        })

    b_s5 = pd.Series(bv).rolling(cfg["b_smooth_w"], center=True, min_periods=3).mean().values
    b_s10 = pd.Series(bv).rolling(10, center=True, min_periods=5).mean().values
    valid_b30 = m30 & np.isfinite(b_s5)

    b_min_t, b_min_val, b_min_n3s = np.nan, np.nan, np.nan
    if valid_b30.any():
        v_idx = np.where(valid_b30)[0]
        imin = v_idx[int(np.argmin(b_s5[v_idx]))]
        b_min_t = float(t_r[imin])
        b_min_val = float(b_s5[imin])
        b_min_n3s = float(n3s[imin]) if np.isfinite(n3s[imin]) else np.nan

    b_drawdowns = []
    valid_b10 = m30 & np.isfinite(b_s10)
    if valid_b10.any():
        v10 = np.where(valid_b10)[0]
        i_ptr = 0
        while i_ptr < len(v10) - 1:
            hi_pos = i_ptr
            while hi_pos + 1 < len(v10) and b_s10[v10[hi_pos + 1]] >= b_s10[v10[hi_pos]]:
                hi_pos += 1
            if hi_pos >= len(v10) - 1:
                break
            hi_idx = v10[hi_pos]
            hi_val = float(b_s10[hi_idx])
            lo_pos = hi_pos + 1
            best_lo_pos = lo_pos
            best_lo_val = float(b_s10[v10[lo_pos]])
            scan = hi_pos + 1
            while scan < len(v10):
                cur_val = float(b_s10[v10[scan]])
                if cur_val < best_lo_val:
                    best_lo_val = cur_val
                    best_lo_pos = scan
                elif cur_val > best_lo_val + 0.12:
                    break
                scan += 1
            lo_idx = v10[best_lo_pos]
            drop_mag = hi_val - best_lo_val
            dur = float(t_r[lo_idx] - t_r[hi_idx])
            seg_n3s = n3s[hi_idx : lo_idx + 1]
            med_n3s = float(np.nanmedian(seg_n3s)) if np.isfinite(seg_n3s).any() else 0.0
            min_n3s = float(np.nanmin(seg_n3s)) if np.isfinite(seg_n3s).any() else 0.0
            if drop_mag >= cfg["b_drop_min_delta"] and dur >= cfg["b_drop_min_dur"]:
                b_drawdowns.append({
                    "t_start": float(t_r[hi_idx]),
                    "t_end": float(t_r[lo_idx]),
                    "dur_s": dur,
                    "b_start": hi_val,
                    "b_end": best_lo_val,
                    "delta_b": drop_mag,
                    "rel_drop_pct": 100.0 * drop_mag / max(hi_val, 1e-6),
                    "med_N3s": med_n3s,
                    "min_N3s": min_n3s,
                    "sparse_flag": med_n3s < cfg["b_min_n3s_median"],
                })
            i_ptr = max(best_lo_pos + 1, scan)

    non_sparse_dd = [d for d in b_drawdowns if not d["sparse_flag"]]
    pool_dd = non_sparse_dd if non_sparse_dd else b_drawdowns
    if pool_dd:
        best_dd = max(pool_dd, key=lambda d: d["delta_b"])
        b_r1_start = best_dd["t_start"]
        b_r1_end = best_dd["t_end"]
        b_r1_sig = (
            f"start={best_dd['t_start']:.0f}s (b={best_dd['b_start']:.2f}) -> "
            f"end={best_dd['t_end']:.0f}s (b={best_dd['b_end']:.2f}), "
            f"dB=-{best_dd['delta_b']:.2f}, dur={best_dd['dur_s']:.0f}s, medN3s={best_dd['med_N3s']:.0f}"
        )
    else:
        b_r1_start, b_r1_end = np.nan, np.nan
        b_r1_sig = f"No sustained drop >= {cfg['b_drop_min_delta']}"

    rows.append({
        "Specimen": code, "Parameter": "b_value", "Method_ID": "B_R1_MainSustainedDrop_Onset",
        "Category": "Retrospective_PrePeak", "Is_Primary": True,
        "Time_s": b_r1_start, "Time_End_or_Extremum_s": b_r1_end,
        "Significance_Metric": b_r1_sig,
        "Selection_Rule": "Primary sustained pre-peak b-value decline onset (10-s smoothed drawdown dB >= 0.30, dur >= 5 s, med N_3s >= 20).",
    })

    db10 = np.full_like(b_s5, np.nan)
    db10[10:] = b_s5[10:] - b_s5[:-10]
    v_db = m30 & np.isfinite(db10)
    b_r2_t, b_r2_end, b_r2_sig = np.nan, np.nan, "insufficient valid b"
    if v_db.sum() >= 20:
        mu_db, sd_db = float(db10[v_db].mean()), float(db10[v_db].std())
        thr_db = mu_db - 1.5 * sd_db
        cond_db = v_db & (db10 < thr_db)
        cands_db = []
        i = 0
        while i < len(t_r):
            if cond_db[i]:
                j = i
                while j < len(t_r) and cond_db[j]:
                    j += 1
                if j - i >= cfg["b_deriv_sustain"]:
                    net_drop = float(b_s5[max(0, i - 5)] - np.nanmin(b_s5[i:j]))
                    if net_drop >= cfg["b_deriv_min_net_drop"]:
                        cands_db.append((float(t_r[i]), float(t_r[j - 1]), net_drop))
                i = j
            else:
                i += 1
        if cands_db:
            best_c = max(cands_db, key=lambda c: c[2])
            b_r2_t, b_r2_end = best_c[0], best_c[1]
        b_r2_sig = f"thr_dB10={thr_db:.3f}, n_cands={len(cands_db)}"
    rows.append({
        "Specimen": code, "Parameter": "b_value", "Method_ID": "B_R2_NegDeriv_Sustained",
        "Category": "Retrospective_PrePeak", "Is_Primary": False,
        "Time_s": b_r2_t, "Time_End_or_Extremum_s": b_r2_end,
        "Significance_Metric": b_r2_sig,
        "Selection_Rule": "Onset of strongest >=5s sustained negative 10-s b-change (< mean - 1.5*SD) with net drop >= 0.25.",
    })

    vb_idx = np.where(valid_b30)[0]
    pw_b = fit_continuous_2seg_pwlin(t_r[vb_idx], b_s5[vb_idx], min_seg=20) if len(vb_idx) >= 50 else None
    b_r3_t = pw_b["x_knot"] if (pw_b and pw_b["b2"] < 0 and pw_b["b2"] < pw_b["b1"]) else np.nan
    b_r3_sig = (
        f"knot={pw_b['x_knot']:.0f}s, b1={pw_b['b1']:.5f}/s, b2={pw_b['b2']:.5f}/s"
        if pw_b else "failed"
    )
    rows.append({
        "Specimen": code, "Parameter": "b_value", "Method_ID": "B_R3_PiecewiseLinear_Downturn",
        "Category": "Retrospective_PrePeak", "Is_Primary": False,
        "Time_s": b_r3_t, "Time_End_or_Extremum_s": np.nan,
        "Significance_Metric": b_r3_sig,
        "Selection_Rule": "Continuous 2-segment broken-stick OLS on 5-s smoothed b(30s..t_p) with b2 < 0 and b2 < b1.",
    })

    rows.append({
        "Specimen": code, "Parameter": "b_value", "Method_ID": "B_R4_PrePeak_Minimum_Control",
        "Category": "Retrospective_PrePeak", "Is_Primary": False,
        "Time_s": b_min_t, "Time_End_or_Extremum_s": b_min_t,
        "Significance_Metric": f"min_b5s={b_min_val:.3f} @ {b_min_t:.0f}s, medN3s={b_min_n3s:.0f}",
        "Selection_Rule": "Timing of minimum 5-s smoothed pre-peak b-value (t>=30s..t_p).",
    })

    return rows


def evaluate_online_traditional_controls(df_sec: pd.DataFrame, meta: dict):
    cfg = ANALYSIS_CONFIG["online_traditional_controls"]
    start_s = ANALYSIS_CONFIG["online_start_sec_idx"]
    code = meta["Specimen"]
    pk_t = meta["Peak_Time_s"]
    t50 = meta["T_50pct_Stress_s"]

    sec = df_sec["Sec_Start_s"].values
    er = df_sec["Event_Rate"].values
    cum = df_sec["Cum_Events"].values
    bv = df_sec["b_value_1s"].values
    n = len(sec)

    rows = []

    for k in cfg["er_k_grid"]:
        for floor_v in [cfg["er_min_floor"], 0.0]:
            cond = np.zeros(n, dtype=bool)
            for i in range(cfg["er_lookback"], n):
                h = er[i - cfg["er_lookback"] : i]
                thr = float(np.mean(h) + k * np.std(h))
                cond[i] = er[i] > max(floor_v, thr)
            tag_f = "floor5" if floor_v > 0 else "nofloor"
            for T in cfg["T_grid"]:
                t_all = online_first_confirm(cond, sec, T, start_s=start_s)
                pre_ok = np.isfinite(t_all) and (t_all < pk_t)
                post_only = np.isfinite(t_all) and (t_all >= pk_t)
                n_low = online_count_low_stress_episodes(cond, sec, t50, T, start_s=start_s)
                rows.append({
                    "Specimen": code, "Parameter": "Event_Rate",
                    "Method_ID": f"Online_ER_k{k:.1f}_{tag_f}_T{T}s",
                    "Category": "Online_Causal_Traditional",
                    "Is_Default_Rule": (k == 3.0 and floor_v == 5.0),
                    "Param_k_or_mult": k, "Extra_Param": tag_f, "Sustained_T_s": T,
                    "Confirm_Time_All_s": t_all,
                    "Confirm_Time_PrePeak_s": t_all if pre_ok else np.nan,
                    "Status": "PrePeak" if pre_ok else ("PostPeak_Only" if post_only else "Not_Triggered"),
                    "LowStress_Episodes_Below50pct": n_low,
                })

    for m in cfg["cum_mult_grid"]:
        cond = compute_online_cum_slope_cond(
            cum, sec, mult=m, local_w=cfg["cum_local_w"], min_floor=cfg["cum_min_floor"], start_s=start_s
        )
        for T in cfg["T_grid"]:
            t_all = online_first_confirm(cond, sec, T, start_s=start_s)
            pre_ok = np.isfinite(t_all) and (t_all < pk_t)
            post_only = np.isfinite(t_all) and (t_all >= pk_t)
            n_low = online_count_low_stress_episodes(cond, sec, t50, T, start_s=start_s)
            rows.append({
                "Specimen": code, "Parameter": "Cumulative_AE",
                "Method_ID": f"Online_CumAE_m{int(m)}x_T{T}s",
                "Category": "Online_Causal_Traditional",
                "Is_Default_Rule": (m == 3.0),
                "Param_k_or_mult": m, "Extra_Param": "floor5", "Sustained_T_s": T,
                "Confirm_Time_All_s": t_all,
                "Confirm_Time_PrePeak_s": t_all if pre_ok else np.nan,
                "Status": "PrePeak" if pre_ok else ("PostPeak_Only" if post_only else "Not_Triggered"),
                "LowStress_Episodes_Below50pct": n_low,
            })

    for k in cfg["b_k_grid"]:
        for cap in cfg["b_cap_values"]:
            cond = np.zeros(n, dtype=bool)
            for i in range(start_s, n):
                if not np.isfinite(bv[i]):
                    continue
                hb = bv[:i]
                hb = hb[np.isfinite(hb)]
                if len(hb) >= cfg["b_min_hist"]:
                    thr = float(np.mean(hb) - k * np.std(hb))
                    if cap is not None:
                        thr = min(cap, thr)
                    cond[i] = bv[i] < thr
            tag_c = "cap0.75" if cap is not None else "nocap"
            for T in cfg["T_grid"]:
                t_all = online_first_confirm(cond, sec, T, start_s=start_s)
                pre_ok = np.isfinite(t_all) and (t_all < pk_t)
                post_only = np.isfinite(t_all) and (t_all >= pk_t)
                n_low = online_count_low_stress_episodes(cond, sec, t50, T, start_s=start_s)
                rows.append({
                    "Specimen": code, "Parameter": "b_value",
                    "Method_ID": f"Online_bVal_k{k:.1f}_{tag_c}_T{T}s",
                    "Category": "Online_Causal_Traditional",
                    "Is_Default_Rule": (k == 1.5 and cap == 0.75),
                    "Param_k_or_mult": k, "Extra_Param": tag_c, "Sustained_T_s": T,
                    "Confirm_Time_All_s": t_all,
                    "Confirm_Time_PrePeak_s": t_all if pre_ok else np.nan,
                    "Status": "PrePeak" if pre_ok else ("PostPeak_Only" if post_only else "Not_Triggered"),
                    "LowStress_Episodes_Below50pct": n_low,
                })

    return rows


def run_online_cusum(x: np.ndarray, valid_mask: np.ndarray, sec: np.ndarray, drift: float, h_thr: float, start_s: int = 30, extra_floor_mask=None):
    n = len(sec)
    S = np.zeros(n, dtype=float)
    cond_hit = np.zeros(n, dtype=bool)
    for i in range(n):
        s = int(sec[i])
        if s < start_s or not valid_mask[i]:
            S[i] = 0.0
            continue
        hist = x[:i][valid_mask[:i]]
        if len(hist) < 10:
            S[i] = 0.0
            continue
        mu0 = float(np.mean(hist))
        prev_s = S[i - 1] if i > 0 else 0.0
        S[i] = max(0.0, prev_s + (float(x[i]) - mu0 - drift))
        ok_extra = True if extra_floor_mask is None else bool(extra_floor_mask[i])
        if S[i] >= h_thr and ok_extra:
            cond_hit[i] = True
    return S, cond_hit


def evaluate_toc_vc_online(df_sec: pd.DataFrame, meta: dict):
    cfg = ANALYSIS_CONFIG["toc_vc_online"]
    start_s = ANALYSIS_CONFIG["online_start_sec_idx"]
    code = meta["Specimen"]
    pk_t = meta["Peak_Time_s"]
    t50 = meta["T_50pct_Stress_s"]

    sec = df_sec["Sec_Start_s"].values
    vw = df_sec["Valid_Win"].values
    hp4 = df_sec["HardP4"].values
    sp4 = df_sec["SoftP4"].values
    p34 = df_sec["SoftP3_plus_P4"].values
    idx_I = df_sec["Index_I_Raw"].values
    idx_D = df_sec["Index_D_P4minusP3"].values
    valid = (vw > 0) & np.isfinite(sp4)
    n = len(sec)

    rows = []

    def add_rule(group, method_id, cond_arr, T_sec, desc, param_str):
        t_all = online_first_confirm(cond_arr, sec, T_sec, start_s=start_s)
        pre_ok = np.isfinite(t_all) and (t_all < pk_t)
        post_only = np.isfinite(t_all) and (t_all >= pk_t)
        n_low = online_count_low_stress_episodes(cond_arr, sec, t50, T_sec, start_s=start_s)
        rows.append({
            "Specimen": code, "Group": group, "Method_ID": method_id,
            "Category": "Online_Causal_TOC_VC",
            "Params": param_str, "Sustained_T_s": T_sec,
            "Confirm_Time_All_s": t_all,
            "Confirm_Time_PrePeak_s": t_all if pre_ok else np.nan,
            "Status": "PrePeak" if pre_ok else ("PostPeak_Only" if post_only else "Not_Triggered"),
            "LowStress_Episodes_Below50pct": n_low,
            "Rule_Description": desc,
        })

    for theta in cfg["group_A_hard_theta_grid"]:
        for T in cfg["group_A_T_grid"]:
            cond = valid & (hp4 > theta)
            add_rule(
                "A_HardP4", f"A_HardP4_gt{theta:.2f}_T{T}s", cond, T,
                f"HardP4 > {theta:.2f} for {T} consecutive seconds (Valid_Win>=1).",
                f"theta={theta:.2f}, T={T}s, minWin=1",
            )
    for mw in cfg["group_A_min_valid_win_grid"]:
        if mw == 1:
            continue
        cond = (vw >= mw) & np.isfinite(hp4) & (hp4 > 0.50)
        add_rule(
            "A_SparseWin_Sens", f"A_HardP4_gt0.50_T5s_minWin{mw}", cond, 5,
            f"HardP4 > 0.50 with Valid_Win >= {mw}/10 for T=5 s.",
            f"theta=0.50, T=5s, minWin={mw}",
        )

    for theta in cfg["group_B_soft_theta_grid"]:
        for T in cfg["group_B_T_grid"]:
            cond = valid & (sp4 >= theta)
            add_rule(
                "B1_SoftP4_Threshold", f"B1_SoftP4_ge{theta:.2f}_T{T}s", cond, T,
                f"SoftP4 >= {theta:.2f} for {T} consecutive seconds.",
                f"theta={theta:.2f}, T={T}s",
            )

    sp4_ser = pd.Series(np.where(valid, sp4, np.nan))
    for W in cfg["group_B_ma_windows"]:
        ma = sp4_ser.rolling(W, min_periods=max(3, W // 2)).mean().values
        for theta in cfg["group_B_ma_thetas"]:
            for T in [1, 3, 5]:
                if W >= 10 and T == 5 and theta not in (0.60, 0.70):
                    continue
                cond = valid & np.isfinite(ma) & (ma >= theta)
                add_rule(
                    "B2_SoftP4_CausalMA", f"B2_SoftP4_MA{W}s_ge{theta:.2f}_T{T}s", cond, T,
                    f"Causal backward {W}-s moving average of SoftP4 >= {theta:.2f} sustained {T} s.",
                    f"W={W}s, theta={theta:.2f}, T={T}s",
                )

    for k in cfg["group_B_zscore_k_grid"]:
        cond = np.zeros(n, dtype=bool)
        for i in range(start_s, n):
            if not valid[i]:
                continue
            h = sp4[:i][valid[:i]]
            if len(h) >= 10:
                thr = float(np.mean(h) + k * np.std(h))
                cond[i] = (sp4[i] > thr) and (sp4[i] >= cfg["group_B_zscore_floor"])
        for T in [3, 5]:
            add_rule(
                "B3_SoftP4_HistSurge", f"B3_SoftP4_HistZ_k{k:.1f}_T{T}s", cond, T,
                f"SoftP4 > causal_mean + {k:.1f}*causal_SD and SoftP4 >= 0.50 for {T} s.",
                f"k={k:.1f}, floor=0.50, T={T}s",
            )

    ma5 = sp4_ser.rolling(5, min_periods=3).mean().values
    d_ma5 = np.diff(ma5, prepend=np.nan)
    net5 = np.full(n, np.nan)
    net5[5:] = ma5[5:] - ma5[:-5]
    cond_pos_slope = (
        valid
        & np.isfinite(d_ma5)
        & np.isfinite(net5)
        & (d_ma5 > 0)
        & (net5 >= cfg["group_B_slope_rise_min"])
        & (ma5 >= cfg["group_B_slope_ma_floor"])
    )
    for T in [3, 5]:
        add_rule(
            "B4_SoftP4_PosSlope", f"B4_SoftP4_MA5Rise_T{T}s", cond_pos_slope, T,
            f"Causal MA5(SoftP4) rising with 5-s net rise >= 0.25 and MA5 >= 0.45 for {T} s.",
            f"rise>=0.25, ma5>=0.45, T={T}s",
        )

    cusum_store = {}
    for drift in cfg["group_B_cusum_drifts"]:
        for h_thr in cfg["group_B_cusum_h_grid"]:
            S_arr, hit_raw = run_online_cusum(
                sp4, valid, sec, drift=drift, h_thr=h_thr, start_s=start_s, extra_floor_mask=(sp4 >= 0.50)
            )
            if drift == 0.20 and h_thr == 2.5:
                cusum_store["SoftP4_CUSUM_d0.20_h2.5"] = S_arr
            add_rule(
                "B5_SoftP4_CUSUM", f"B5_SoftP4_CUSUM_d{drift:.2f}_h{h_thr:.1f}", hit_raw, 1,
                f"Online CUSUM on SoftP4 (drift={drift:.2f}, h={h_thr:.1f}, SoftP4>=0.50).",
                f"drift={drift:.2f}, h={h_thr:.1f}, gate>=0.50",
            )

    for tau in cfg["group_C_I_denom_floors"]:
        for theta in cfg["group_C_I_theta_grid"]:
            cond = valid & np.isfinite(p34) & (p34 >= tau) & np.isfinite(idx_I) & (idx_I >= theta)
            for T in cfg["group_C_T_grid"]:
                add_rule(
                    "C1_Trans_IndexI", f"C1_IndexI_ge{theta:.2f}_P34ge{tau:.2f}_T{T}s", cond, T,
                    f"Transition ratio I=P4/(P3+P4) >= {theta:.2f} with P3+P4 >= {tau:.2f} for {T} s.",
                    f"I>={theta:.2f}, P34>={tau:.2f}, T={T}s",
                )

    tau_d = cfg["group_C_D_denom_floor"]
    for delta in cfg["group_C_D_delta_grid"]:
        cond = valid & np.isfinite(p34) & (p34 >= tau_d) & np.isfinite(idx_D) & (idx_D >= delta)
        for T in cfg["group_C_T_grid"]:
            add_rule(
                "C2_Trans_IndexD", f"C2_IndexD_ge{delta:.2f}_P34ge{tau_d:.2f}_T{T}s", cond, T,
                f"Margin D=P4-P3 >= {delta:.2f} with P3+P4 >= {tau_d:.2f} for {T} s.",
                f"D>={delta:.2f}, P34>={tau_d:.2f}, T={T}s",
            )

    for h_thr in [2.0, 3.0]:
        S_d, hit_d = run_online_cusum(
            idx_D, valid & (p34 >= 0.50), sec, drift=0.25, h_thr=h_thr, start_s=start_s,
            extra_floor_mask=(idx_D > 0.0) & (p34 >= 0.50),
        )
        if h_thr == 3.0:
            cusum_store["IndexD_CUSUM_d0.25_h3.0"] = S_d
        add_rule(
            "C3_Trans_IndexD_CUSUM", f"C3_IndexD_CUSUM_h{h_thr:.1f}", hit_d, 1,
            f"Online CUSUM on D=P4-P3 (drift=0.25, h={h_thr:.1f}, D>0 & P3+P4>=0.50).",
            f"drift=0.25, h={h_thr:.1f}",
        )

    return rows, cusum_store


def extract_all_sustained_episodes(df_sec: pd.DataFrame, meta: dict):
    min_len = ANALYSIS_CONFIG["toc_vc_online"]["group_D_min_episode_len"]
    start_s = ANALYSIS_CONFIG["online_start_sec_idx"]
    code = meta["Specimen"]
    pk_t = meta["Peak_Time_s"]
    t_ej = meta["CCD_Ejection_s"]
    t_spall = meta["CCD_Spall_s"]
    t50 = meta["T_50pct_Stress_s"]

    sec = df_sec["Sec_Start_s"].values
    vw = df_sec["Valid_Win"].values
    hp4 = df_sec["HardP4"].values
    sp4 = df_sec["SoftP4"].values
    er = df_sec["Event_Rate"].values
    bv = df_sec["b_value_1s"].values
    n3s = df_sec["N3s_Median"].values
    stress = df_sec["Stress_1s_Mean_MPa"].values
    s_ratio = df_sec["Stress_Ratio_Pct"].values
    valid = (vw > 0) & np.isfinite(sp4)

    criteria_defs = [
        ("HardP4_gt0.50", valid & (hp4 > 0.50)),
        ("SoftP4_ge0.50", valid & (sp4 >= 0.50)),
        ("SoftP4_ge0.70", valid & (sp4 >= 0.70)),
        ("SoftP4_ge0.75", valid & (sp4 >= 0.75)),
    ]

    ep_rows = []
    for crit_name, cond in criteria_defs:
        first_confirm_t5 = online_first_confirm(cond, sec, min_consec=5, start_s=start_s)
        i = 0
        ep_num = 0
        while i < len(sec):
            if cond[i]:
                j = i
                while j < len(sec) and cond[j]:
                    j += 1
                dur = j - i
                if dur >= min_len:
                    ep_num += 1
                    s_start = int(sec[i])
                    s_end = float(sec[j - 1] + 1.0)
                    eff_start = max(s_start, start_s)
                    eff_len = int(sec[j - 1]) - eff_start + 1
                    t_conf5 = float(eff_start + 5.0) if (eff_len >= 5 and sec[j - 1] >= start_s) else np.nan
                    is_first_conf = bool(
                        np.isfinite(t_conf5) and np.isfinite(first_confirm_t5) and abs(t_conf5 - first_confirm_t5) < 1e-6
                    )

                    post_slice = cond[j : min(len(sec), int(np.floor(pk_t)))]
                    relapsed = bool(len(post_slice) >= 5 and (~post_slice).sum() >= 5)
                    if s_start < start_s:
                        phase_type = "Initial_Compaction (<30s)"
                    elif s_end < t50:
                        phase_type = "LowStress_Transient (<50% sigma_p)"
                    elif s_start >= pk_t:
                        phase_type = "PostPeak"
                    elif relapsed and s_end < t_ej:
                        phase_type = "MidLoading_Transient_Then_Relapse"
                    elif s_start < t_ej and not relapsed:
                        phase_type = "PreEjection_Sustained_LockIn"
                    elif s_start < t_spall and not relapsed:
                        phase_type = "Ejection_to_Spall_LockIn"
                    elif s_start < pk_t:
                        phase_type = "PrePeak_Final_LockIn"
                    else:
                        phase_type = "Other"

                    ep_rows.append({
                        "Specimen": code,
                        "Criterion": crit_name,
                        "Episode_Idx": ep_num,
                        "Start_s": float(s_start),
                        "Online_Confirm_T5_s": t_conf5,
                        "End_s": s_end,
                        "Duration_s": int(dur),
                        "Is_First_Online_T5_Confirm": is_first_conf,
                        "Relapsed_Before_Peak": relapsed,
                        "Mean_SoftP4": round(float(np.nanmean(sp4[i:j])), 4),
                        "Min_SoftP4": round(float(np.nanmin(sp4[i:j])), 4),
                        "Max_SoftP4": round(float(np.nanmax(sp4[i:j])), 4),
                        "Mean_HardP4": round(float(np.nanmean(hp4[i:j])), 4),
                        "Mean_ValidWin_Coverage": round(float(np.mean(vw[i:j]) / 10.0), 3),
                        "Min_ValidWin": int(np.min(vw[i:j])),
                        "Mean_EventRate": round(float(np.mean(er[i:j])), 1),
                        "Mean_b_Value": round(float(np.nanmean(bv[i:j])), 3) if np.isfinite(bv[i:j]).any() else np.nan,
                        "Median_N3s": round(float(np.nanmedian(n3s[i:j])), 1) if np.isfinite(n3s[i:j]).any() else np.nan,
                        "Start_Stress_MPa": round(float(stress[i]), 2) if np.isfinite(stress[i]) else np.nan,
                        "Start_StressRatio_Pct": round(float(s_ratio[i]), 1) if np.isfinite(s_ratio[i]) else np.nan,
                        "End_StressRatio_Pct": round(float(s_ratio[j - 1]), 1) if np.isfinite(s_ratio[j - 1]) else np.nan,
                        "Episode_Phase_Type": phase_type,
                    })
                i = j
            else:
                i += 1
    return ep_rows


def build_leadtime_and_summary_tables(df_retro, df_onl_trad, df_toc, metas_by_code):
    records = []

    for _, r in df_retro.iterrows():
        m = metas_by_code[r["Specimen"]]
        t_m = r["Time_s"]
        records.append({
            "Group_Mode": "Retrospective_PrePeak",
            "Family": r["Parameter"],
            "Method_ID": r["Method_ID"],
            "Is_Primary_or_Highlight": bool(r["Is_Primary"]),
            "Specimen": r["Specimen"],
            "Method_Time_s": t_m,
            "Status": "PrePeak" if (np.isfinite(t_m) and t_m < m["Peak_Time_s"]) else ("PostPeak_Only" if np.isfinite(t_m) else "Not_Triggered"),
            "LowStress_Episodes_Below50pct": np.nan,
            "t_vis": m["CCD_Visible_s"], "t_ej": m["CCD_Ejection_s"], "t_spall": m["CCD_Spall_s"], "t_peak": m["Peak_Time_s"],
        })

    for _, r in df_onl_trad.iterrows():
        m = metas_by_code[r["Specimen"]]
        t_m = r["Confirm_Time_All_s"]
        records.append({
            "Group_Mode": "Online_Causal_Traditional",
            "Family": r["Parameter"],
            "Method_ID": r["Method_ID"],
            "Is_Primary_or_Highlight": bool(r["Is_Default_Rule"] and r["Sustained_T_s"] == 5),
            "Specimen": r["Specimen"],
            "Method_Time_s": t_m,
            "Status": r["Status"],
            "LowStress_Episodes_Below50pct": r["LowStress_Episodes_Below50pct"],
            "t_vis": m["CCD_Visible_s"], "t_ej": m["CCD_Ejection_s"], "t_spall": m["CCD_Spall_s"], "t_peak": m["Peak_Time_s"],
        })

    highlight_toc = {
        "A_HardP4_gt0.50_T5s", "B1_SoftP4_ge0.70_T5s", "B1_SoftP4_ge0.75_T5s",
        "B2_SoftP4_MA10s_ge0.70_T1s", "B3_SoftP4_HistZ_k2.0_T5s",
        "B5_SoftP4_CUSUM_d0.20_h2.5", "C1_IndexI_ge0.70_P34ge0.50_T5s",
        "C2_IndexD_ge0.40_P34ge0.50_T5s", "C3_IndexD_CUSUM_h3.0",
    }
    for _, r in df_toc.iterrows():
        m = metas_by_code[r["Specimen"]]
        t_m = r["Confirm_Time_All_s"]
        records.append({
            "Group_Mode": "Online_Causal_TOC_VC",
            "Family": r["Group"],
            "Method_ID": r["Method_ID"],
            "Is_Primary_or_Highlight": r["Method_ID"] in highlight_toc,
            "Specimen": r["Specimen"],
            "Method_Time_s": t_m,
            "Status": r["Status"],
            "LowStress_Episodes_Below50pct": r["LowStress_Episodes_Below50pct"],
            "t_vis": m["CCD_Visible_s"], "t_ej": m["CCD_Ejection_s"], "t_spall": m["CCD_Spall_s"], "t_peak": m["Peak_Time_s"],
        })

    df_detail = pd.DataFrame(records)
    for col_ref, col_dt in [
        ("t_vis", "Delta_Vis_s"),
        ("t_ej", "Delta_Ejection_s"),
        ("t_spall", "Delta_Spall_s"),
        ("t_peak", "Delta_Peak_s"),
    ]:
        df_detail[col_dt] = np.where(
            np.isfinite(df_detail["Method_Time_s"]),
            np.round(df_detail[col_ref] - df_detail["Method_Time_s"], 2),
            np.nan,
        )
    df_detail["Norm_t_over_tp_Pct"] = np.where(
        np.isfinite(df_detail["Method_Time_s"]),
        np.round(100.0 * df_detail["Method_Time_s"] / df_detail["t_peak"], 2),
        np.nan,
    )
    df_detail["Rel_To_Ejection_PlotX_s"] = np.where(
        np.isfinite(df_detail["Method_Time_s"]),
        np.round(df_detail["Method_Time_s"] - df_detail["t_ej"], 2),
        np.nan,
    )

    sum_rows = []
    for (gmode, fam, mid), grp in df_detail.groupby(["Group_Mode", "Family", "Method_ID"], sort=False):
        n_unid = int((grp["Status"] == "Not_Triggered").sum())
        n_post = int((grp["Status"] == "PostPeak_Only").sum())
        n_prepk = int((grp["Status"] == "PrePeak").sum())
        low_vals = grp["LowStress_Episodes_Below50pct"].dropna()
        n_low_specs = int((low_vals > 0).sum()) if len(low_vals) else np.nan
        n_low_tot = int(low_vals.sum()) if len(low_vals) else np.nan

        row = {
            "Group_Mode": gmode, "Family": fam, "Method_ID": mid,
            "Highlight": bool(grp["Is_Primary_or_Highlight"].any()),
            "N_PrePeak": n_prepk, "N_PostPeak_Only": n_post, "N_Unidentified": n_unid,
            "LowStress_Specs_Below50pct": n_low_specs, "LowStress_TotalEp": n_low_tot,
        }
        for label, col_dt in [
            ("Vis", "Delta_Vis_s"),
            ("Ej", "Delta_Ejection_s"),
            ("Spall", "Delta_Spall_s"),
            ("Peak", "Delta_Peak_s"),
        ]:
            v = grp[col_dt].values
            early_mask = np.isfinite(v) & (v > 0.0)
            lag_mask = np.isfinite(v) & (v <= 0.0)
            row[f"N_Early_{label}"] = int(early_mask.sum())
            row[f"MedLead_Early_{label}_s"] = round(float(np.median(v[early_mask])), 2) if early_mask.any() else np.nan
            row[f"MinLead_Early_{label}_s"] = round(float(np.min(v[early_mask])), 2) if early_mask.any() else np.nan
            row[f"MaxLead_Early_{label}_s"] = round(float(np.max(v[early_mask])), 2) if early_mask.any() else np.nan
            row[f"N_Lag_{label}"] = int(lag_mask.sum())
            row[f"Lag_Details_{label}"] = "; ".join(
                f"{sp}:{dt:+.1f}s"
                for sp, dt in zip(grp["Specimen"].values[lag_mask], v[lag_mask])
            )
        for sp_code in ["G-C", "S-C", "G-R", "S-R", "G-D", "S-D"]:
            sub_sp = grp[grp["Specimen"] == sp_code]
            if len(sub_sp):
                tm = sub_sp["Method_Time_s"].iloc[0]
                dt_ej = sub_sp["Delta_Ejection_s"].iloc[0]
                row[f"{sp_code}_t"] = round(float(tm), 1) if np.isfinite(tm) else np.nan
                row[f"{sp_code}_dEj"] = round(float(dt_ej), 1) if np.isfinite(dt_ej) else np.nan
        sum_rows.append(row)

    return df_detail, pd.DataFrame(sum_rows)


def compute_diagnostic_intervals(spec_dfs: dict):
    specs_intervals = [
        ("G-C", "330-376 s (Pre-ejection)", 330, 376),
        ("G-C", "376-416 s (Ejection to spalling)", 376, 416),
        ("G-C", "416-430 s (Sustained surge onset)", 416, 430),
        ("S-C", "260-275 s (Stage IV episode)", 260, 275),
        ("S-C", "276-301 s (Pre-ejection interval)", 276, 301),
        ("S-C", "301-351 s (Ejection to peak)", 301, 351),
        ("G-R", "239-247 s (Mid-loading transient)", 239, 247),
        ("G-R", "430-461 s (Late pre-ejection)", 430, 461),
        ("G-R", "461-478 s (Ejection to peak)", 461, 478),
        ("S-R", "195-200 s (Mid-loading burst)", 195, 200),
        ("S-R", "220-249 s (Pre-ejection climb)", 220, 249),
        ("S-R", "249-270 s (Ejection to spalling)", 249, 270),
        ("S-R", "295-308 s (Pre-peak transition)", 295, 308),
        ("G-D", "350-376 s (Pre-ejection surge)", 350, 376),
        ("G-D", "376-400 s (Ejection to spalling)", 376, 400),
        ("S-D", "280-309 s (Pre-buckling)", 280, 309),
        ("S-D", "310-319 s (Buckling to ejection)", 310, 319),
        ("S-D", "320-327 s (Ejection to peak)", 320, 327),
    ]
    diag_rows = []
    for code, label, s0, s1 in specs_intervals:
        df = spec_dfs[code]
        sub = df[(df["Sec_Start_s"] >= s0) & (df["Sec_Start_s"] <= s1)]
        v = sub[sub["Valid_Win"] > 0]
        row = {
            "Specimen": code,
            "Interval_Label": label,
            "Sec_Range": f"[{s0}, {s1}]",
            "N_Seconds": len(sub),
            "N_Valid_Seconds": len(v),
            "Mean_ValidWin": round(float(sub["Valid_Win"].mean()), 2),
            "Min_ValidWin": int(sub["Valid_Win"].min()),
            "Mean_HardP4": round(float(v["HardP4"].mean()), 4) if len(v) else np.nan,
            "Max_HardP4": round(float(v["HardP4"].max()), 4) if len(v) else np.nan,
            "Mean_SoftP3": round(float(v["SoftP3"].mean()), 4) if len(v) else np.nan,
            "Mean_SoftP4": round(float(v["SoftP4"].mean()), 4) if len(v) else np.nan,
            "Min_SoftP4": round(float(v["SoftP4"].min()), 4) if len(v) else np.nan,
            "Max_SoftP4": round(float(v["SoftP4"].max()), 4) if len(v) else np.nan,
            "Mean_IndexD": round(float(v["Index_D_P4minusP3"].mean()), 4) if len(v) else np.nan,
            "Mean_ER": round(float(sub["Event_Rate"].mean()), 1),
            "Max_ER": round(float(sub["Event_Rate"].max()), 1),
            "Mean_b": round(float(v["b_value_1s"].mean()), 3) if len(v) and v["b_value_1s"].notna().any() else np.nan,
            "Min_b": round(float(v["b_value_1s"].min()), 3) if len(v) and v["b_value_1s"].notna().any() else np.nan,
            "Median_N3s": round(float(v["N3s_Median"].median()), 1) if len(v) and v["N3s_Median"].notna().any() else np.nan,
            "Mean_StressRatio_Pct": round(float(sub["Stress_Ratio_Pct"].mean()), 1),
        }
        for f in FEATS_9:
            col_f = f"Feat_{f}"
            row[f"Med_{f}"] = round(float(v[col_f].median()), 2) if len(v) and v[col_f].notna().any() else np.nan
        diag_rows.append(row)
    return pd.DataFrame(diag_rows)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    model_path = resolve_model_path()
    if not model_path.exists():
        raise FileNotFoundError(str(model_path))
    model = joblib.load(model_path)

    spec_dfs = {}
    spec_raws = {}
    metas_list = []
    metas_by_code = {}
    retro_rows = []
    onl_trad_rows = []
    toc_rows = []
    ep_rows = []

    for sp_info in UNIAXIAL_SPECS:
        code = sp_info["code"]
        df_sec, raw_payload, meta = load_uniaxial_specimen_bundle(sp_info, model)

        retro_rows.extend(extract_retrospective_traditional(df_sec, meta))
        onl_trad_rows.extend(evaluate_online_traditional_controls(df_sec, meta))

        t_rows, cusum_store = evaluate_toc_vc_online(df_sec, meta)
        toc_rows.extend(t_rows)
        for cname, carr in cusum_store.items():
            df_sec[cname] = carr

        ep_rows.extend(extract_all_sustained_episodes(df_sec, meta))

        spec_dfs[code] = df_sec
        spec_raws[code] = raw_payload
        metas_list.append(meta)
        metas_by_code[code] = meta

    df_meta = pd.DataFrame(metas_list)
    df_retro = pd.DataFrame(retro_rows)
    df_onl_trad = pd.DataFrame(onl_trad_rows)
    df_toc = pd.DataFrame(toc_rows)
    df_ep = pd.DataFrame(ep_rows)

    df_lead_detail, df_lead_summary = build_leadtime_and_summary_tables(
        df_retro, df_onl_trad, df_toc, metas_by_code
    )
    df_diag = compute_diagnostic_intervals(spec_dfs)

    with pd.ExcelWriter(OUT_DIR / "01_specimen_per_sec_features.xlsx", engine="openpyxl") as w:
        df_meta.to_excel(w, sheet_name="Specimens_Summary", index=False)
        df_diag.to_excel(w, sheet_name="Diagnostic_Intervals", index=False)
        for code in ["G-C", "S-C", "G-R", "S-R", "G-D", "S-D"]:
            spec_dfs[code].to_excel(w, sheet_name=f"{code}_PerSec", index=False)

    with pd.ExcelWriter(OUT_DIR / "02_traditional_ae_precursors.xlsx", engine="openpyxl") as w:
        df_retro.to_excel(w, sheet_name="Retrospective_PrePeak_All", index=False)
        df_retro[df_retro["Is_Primary"]].to_excel(w, sheet_name="Retrospective_Primary", index=False)
        df_onl_trad.to_excel(w, sheet_name="Online_Causal_Controls_All", index=False)
        df_onl_trad[df_onl_trad["Is_Default_Rule"]].to_excel(w, sheet_name="Online_Default_Rules", index=False)

    with pd.ExcelWriter(OUT_DIR / "03_tocvc_criteria_comparison.xlsx", engine="openpyxl") as w:
        df_lead_summary[df_lead_summary["Group_Mode"] == "Online_Causal_TOC_VC"].to_excel(
            w, sheet_name="TOCVC_Summary_AllRules", index=False
        )
        df_toc.to_excel(w, sheet_name="TOCVC_PerSpecimen_Detail", index=False)

    with pd.ExcelWriter(OUT_DIR / "04_lead_time_comparison.xlsx", engine="openpyxl") as w:
        df_lead_summary[df_lead_summary["Highlight"]].to_excel(w, sheet_name="Highlight_Methods_Comparison", index=False)
        df_lead_summary[df_lead_summary["Group_Mode"] == "Retrospective_PrePeak"].to_excel(w, sheet_name="Summary_Retrospective_Trad", index=False)
        df_lead_summary[df_lead_summary["Group_Mode"] == "Online_Causal_Traditional"].to_excel(w, sheet_name="Summary_Online_Trad", index=False)
        df_lead_summary[df_lead_summary["Group_Mode"] == "Online_Causal_TOC_VC"].to_excel(w, sheet_name="Summary_Online_TOC_VC", index=False)
        df_lead_detail.to_excel(w, sheet_name="All_Methods_PerSpecimen_Delta", index=False)

    with pd.ExcelWriter(OUT_DIR / "05_criteria_sensitivity.xlsx", engine="openpyxl") as w:
        df_toc[df_toc["Group"].isin(["A_HardP4", "A_SparseWin_Sens"])].to_excel(w, sheet_name="TOCVC_GroupA_HardP4_Grid", index=False)
        df_toc[df_toc["Group"].str.startswith("B")].to_excel(w, sheet_name="TOCVC_GroupB_SoftP4_Grid", index=False)
        df_toc[df_toc["Group"].str.startswith("C")].to_excel(w, sheet_name="TOCVC_GroupC_Transition_Grid", index=False)
        df_onl_trad.to_excel(w, sheet_name="Online_Traditional_Param_Grid", index=False)

    with pd.ExcelWriter(OUT_DIR / "06_stage4_sustained_episodes.xlsx", engine="openpyxl") as w:
        df_ep.to_excel(w, sheet_name="All_Episodes_Ge3s", index=False)
        df_ep[df_ep["Duration_s"] >= 5].to_excel(w, sheet_name="Sustained_Episodes_Ge5s", index=False)
        df_ep[df_ep["Criterion"] == "HardP4_gt0.50"].to_excel(w, sheet_name="HardP4_gt0.50", index=False)
        df_ep[df_ep["Criterion"] == "SoftP4_ge0.75"].to_excel(w, sheet_name="SoftP4_ge0.75", index=False)

    plot_bundle = {
        "spec_dfs": spec_dfs,
        "spec_raws": {k: {"stress_raw_t": v["stress_raw_t"], "stress_raw_mpa": v["stress_raw_mpa"]} for k, v in spec_raws.items()},
        "metas_by_code": metas_by_code,
        "df_retro": df_retro,
        "df_onl_trad": df_onl_trad,
        "df_toc": df_toc,
        "df_ep": df_ep,
        "df_lead_detail": df_lead_detail,
        "df_lead_summary": df_lead_summary,
    }
    joblib.dump(plot_bundle, OUT_DIR / "plot_bundle.pkl")

    import main5b_plotting
    main5b_plotting.generate_all_figures(plot_bundle, FIG_DIR)

    print(f"main5b finished in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
