from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SPEC_ORDER = ["G-C", "S-C", "G-R", "S-R", "G-D", "S-D"]
SPEC_LABELS = {
    "G-C": "G-C\n(Granite, Circ.)",
    "S-C": "S-C\n(Sandstone, Circ.)",
    "G-R": "G-R\n(Granite, Rect.)",
    "S-R": "S-R\n(Sandstone, Rect.)",
    "G-D": "G-D\n(Granite, D-shape)",
    "S-D": "S-D\n(Sandstone, D-shape)",
}


def setup_tnr_style():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_multi_format(fig, fig_dir: Path, stem: str):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _lookup_time(df, col_id, mid, sp, col_t):
    sub = df[(df[col_id] == mid) & (df["Specimen"] == sp)]
    if len(sub) == 0:
        return np.nan
    v = sub[col_t].iloc[0]
    return float(v) if pd.notna(v) and np.isfinite(v) else np.nan


def draw_individual_diagnostic_figures(bundle: dict, fig_dir: Path):
    setup_tnr_style()
    spec_dfs = bundle["spec_dfs"]
    spec_raws = bundle["spec_raws"]
    metas = bundle["metas_by_code"]
    df_retro = bundle["df_retro"]
    df_onl_trad = bundle["df_onl_trad"]
    df_toc = bundle["df_toc"]

    for idx, code in enumerate(SPEC_ORDER, 1):
        df = spec_dfs[code]
        raw = spec_raws[code]
        m = metas[code]
        t = df["Sec_Start_s"].values.astype(float)
        t_end = df["Sec_End_s"].values.astype(float)
        x_max = float(t[-1])

        t_vis = m["CCD_Visible_s"]
        t_ej = m["CCD_Ejection_s"]
        t_spall = m["CCD_Spall_s"]
        t_pk = m["Peak_Time_s"]
        t50 = m["T_50pct_Stress_s"]

        fig, axes = plt.subplots(6, 1, figsize=(11.5, 13.5), sharex=True, gridspec_kw={"hspace": 0.14})
        fig.suptitle(
            f"Diagnostic Profile: {code} ({m['Rock']}, {m['Shape']} Opening) | "
            f"Peak = {m['Peak_Stress_MPa']:.2f} MPa @ {t_pk:.1f} s | "
            f"1st Ejection = {t_ej:.1f} s | 1st Spalling = {t_spall:.1f} s",
            fontsize=12.0, fontweight="bold", y=0.995,
        )

        t_er_r1 = _lookup_time(df_retro, "Method_ID", "ER_R1_Exact3Regime_CP", code, "Time_s")
        t_er_onl = _lookup_time(df_onl_trad, "Method_ID", "Online_ER_k3.0_floor5_T5s", code, "Confirm_Time_PrePeak_s")
        t_cum_kn = _lookup_time(df_retro, "Method_ID", "CumAE_R1_Kneedle", code, "Time_s")
        t_cum_pw = _lookup_time(df_retro, "Method_ID", "CumAE_R2_PiecewiseLinear_Full", code, "Time_s")
        t_cum_onl = _lookup_time(df_onl_trad, "Method_ID", "Online_CumAE_m3x_T5s", code, "Confirm_Time_PrePeak_s")
        t_b_r1 = _lookup_time(df_retro, "Method_ID", "B_R1_MainSustainedDrop_Onset", code, "Time_s")
        t_b_r1_end = _lookup_time(df_retro, "Method_ID", "B_R1_MainSustainedDrop_Onset", code, "Time_End_or_Extremum_s")
        t_b_min = _lookup_time(df_retro, "Method_ID", "B_R4_PrePeak_Minimum_Control", code, "Time_s")
        t_b_onl = _lookup_time(df_onl_trad, "Method_ID", "Online_bVal_k1.5_cap0.75_T5s", code, "Confirm_Time_PrePeak_s")

        t_a5 = _lookup_time(df_toc, "Method_ID", "A_HardP4_gt0.50_T5s", code, "Confirm_Time_All_s")
        t_b70 = _lookup_time(df_toc, "Method_ID", "B1_SoftP4_ge0.70_T5s", code, "Confirm_Time_All_s")
        t_b75 = _lookup_time(df_toc, "Method_ID", "B1_SoftP4_ge0.75_T5s", code, "Confirm_Time_All_s")
        t_bcus = _lookup_time(df_toc, "Method_ID", "B5_SoftP4_CUSUM_d0.20_h2.5", code, "Confirm_Time_All_s")
        t_cI = _lookup_time(df_toc, "Method_ID", "C1_IndexI_ge0.70_P34ge0.50_T5s", code, "Confirm_Time_All_s")
        t_cD = _lookup_time(df_toc, "Method_ID", "C2_IndexD_ge0.40_P34ge0.50_T5s", code, "Confirm_Time_All_s")

        for ax in axes:
            ax.axvspan(0, t50, color="#F3F4F6", alpha=0.65, zorder=0)
            if abs(t_vis - t_ej) > 0.2:
                ax.axvline(t_vis, color="#0EA5E9", ls=":", lw=1.3, zorder=3)
            ax.axvline(t_ej, color="#16A34A", ls="--", lw=1.5, zorder=3)
            ax.axvline(t_spall, color="#9333EA", ls="-.", lw=1.4, zorder=3)
            ax.axvline(t_pk, color="#111827", ls="-", lw=1.6, zorder=3)
            ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.6)
            ax.set_xlim(0, x_max)

        ax1 = axes[0]
        ax1.plot(t, df["Event_Rate"].values, color="#1F2937", lw=1.0, label="AE Event Rate (N/s)")
        ax1.set_ylabel("Event Rate\n(N/s)", color="#1F2937")
        ax1_r = ax1.twinx()
        ax1_r.plot(raw["stress_raw_t"], raw["stress_raw_mpa"], color="#1D4ED8", lw=1.3, alpha=0.85, label="Axial Stress (MPa)")
        ax1_r.set_ylabel("Stress\n(MPa)", color="#1D4ED8")
        ax1_r.tick_params(axis="y", colors="#1D4ED8")
        y1_top = max(df["Event_Rate"].max() * 1.12, 50.0)
        ax1.set_ylim(0, y1_top)
        if np.isfinite(t_er_r1):
            ax1.scatter([t_er_r1], [y1_top * 0.86], marker="D", s=55, color="#D97706", edgecolor="k", zorder=6, label=f"Retro ER 3-CP ({t_er_r1:.0f} s)")
        if np.isfinite(t_er_onl):
            ax1.scatter([t_er_onl], [y1_top * 0.72], marker="X", s=60, color="#06B6D4", edgecolor="k", zorder=6, label=f"Online ER T5 ({t_er_onl:.0f} s)")
        h1, l1 = ax1.get_legend_handles_labels()
        h1r, l1r = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h1r, l1 + l1r, loc="upper left", ncol=4, frameon=True, framealpha=0.88, fontsize=8.0)

        milestones = []
        has_buckl = abs(t_vis - t_ej) > 0.2
        if has_buckl:
            milestones.append((t_vis, f"Buckl.\n{t_vis:.1f}s", "#0284C7", -26))
            dx_ej, dx_sp, dx_pk = -8, 12, 30
        else:
            dx_ej = -22 if abs(t_spall - t_ej) < 12 else (-10 if abs(t_spall - t_ej) < 25 else 0)
            dx_sp = 2 if abs(t_spall - t_ej) < 12 else 0
            dx_pk = 22 if abs(t_pk - t_spall) < 12 else 10
        milestones.extend([
            (t_ej, f"1st Ej.\n{t_ej:.1f}s", "#15803D", dx_ej),
            (t_spall, f"Spall\n{t_spall:.1f}s", "#7E22CE", dx_sp),
            (t_pk, f"Peak\n{t_pk:.1f}s", "#111827", dx_pk),
        ])
        for mt, mlbl, mcol, dx_pt in milestones:
            ax1.annotate(
                mlbl, xy=(mt, y1_top), xytext=(dx_pt, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=mcol,
            )

        ax2 = axes[1]
        cum_k = df["Cum_Events"].values / 1000.0
        ax2.plot(t, cum_k, color="#0F766E", lw=1.4, label=r"Cumulative AE ($\times 10^3$)")
        ax2.set_ylabel("Cumul. AE\n" + r"($\times 10^3$)")
        y2_top = max(cum_k.max() * 1.12, 1.0)
        ax2.set_ylim(0, y2_top)
        if np.isfinite(t_cum_kn):
            yk = float(np.interp(t_cum_kn, t, cum_k))
            ax2.scatter([t_cum_kn], [yk], marker="^", s=65, color="#2563EB", edgecolor="k", zorder=6, label=f"Retro Kneedle ({t_cum_kn:.0f} s)")
        if np.isfinite(t_cum_pw):
            yp = float(np.interp(t_cum_pw, t, cum_k))
            ax2.scatter([t_cum_pw], [yp], marker="v", s=60, color="#0284C7", edgecolor="k", zorder=6, label=f"Retro PW-Lin ({t_cum_pw:.0f} s)")
        if np.isfinite(t_cum_onl):
            yo = float(np.interp(t_cum_onl, t, cum_k))
            ax2.scatter([t_cum_onl], [yo], marker="s", s=50, color="#F59E0B", edgecolor="k", zorder=6, label=f"Online CumAE 3x T5 ({t_cum_onl:.0f} s)")
        ax2.legend(loc="upper left", ncol=4, frameon=True, framealpha=0.88, fontsize=8.0)

        ax3 = axes[2]
        ax3_r = ax3.twinx()
        n3s_vals = df["N3s_Median"].fillna(0).values
        ax3_r.fill_between(t, 0, n3s_vals, color="#99F6E4", alpha=0.45, label="3-s Event Count $N_{3s}$")
        ax3_r.set_ylabel("$N_{3s}$\n(events)", color="#0F766E")
        ax3_r.tick_params(axis="y", colors="#0F766E")
        b_vals = df["b_value_1s"].values
        b_s5 = pd.Series(b_vals).rolling(5, center=True, min_periods=3).mean().values
        ax3.plot(t, b_vals, color="#C084FC", lw=0.7, alpha=0.55, label="1-s Mean $b$-value")
        ax3.plot(t, b_s5, color="#6B21A8", lw=1.4, label="5-s Smoothed $b$-value")
        ax3.axhline(0.75, color="#9CA3AF", ls=":", lw=0.9)
        ax3.set_ylabel("$b$-value")
        ax3.set_ylim(0, max(2.4, float(np.nanpercentile(b_vals[np.isfinite(b_vals)], 99)) * 1.15))
        if np.isfinite(t_b_r1) and np.isfinite(t_b_r1_end):
            ax3.axvspan(t_b_r1, t_b_r1_end, color="#FDE68A", alpha=0.40, zorder=1)
            yb1 = float(np.interp(t_b_r1, t[np.isfinite(b_s5)], b_s5[np.isfinite(b_s5)]))
            ax3.scatter([t_b_r1], [yb1], marker="o", s=60, color="#EA580C", edgecolor="k", zorder=6, label=f"Retro $b$ Drop ({t_b_r1:.0f}->{t_b_r1_end:.0f} s)")
        if np.isfinite(t_b_min):
            ybm = float(np.interp(t_b_min, t[np.isfinite(b_s5)], b_s5[np.isfinite(b_s5)]))
            ax3.scatter([t_b_min], [ybm], marker="v", s=50, color="#7C2D12", edgecolor="k", zorder=6, label=f"Retro $b$ Min ({t_b_min:.0f} s)")
        if np.isfinite(t_b_onl):
            ybo = float(np.interp(t_b_onl, t[np.isfinite(b_s5)], b_s5[np.isfinite(b_s5)]))
            ax3.scatter([t_b_onl], [ybo], marker="P", s=55, color="#DC2626", edgecolor="k", zorder=6, label=f"Online $b$ T5 ({t_b_onl:.0f} s)")
        h3, l3 = ax3.get_legend_handles_labels()
        h3r, l3r = ax3_r.get_legend_handles_labels()
        ax3.legend(h3 + h3r, l3 + l3r, loc="upper left", ncol=3, frameon=True, framealpha=0.88, fontsize=7.6)

        ax4 = axes[3]
        ax4.plot(t_end, df["SoftP3"].values, color="#16A34A", lw=0.95, alpha=0.8, label="SoftP3 (Stage III Score)")
        ax4.plot(t_end, df["SoftP4"].values, color="#DC2626", lw=1.1, alpha=0.85, label="SoftP4 (Stage IV Score)")
        ax4.plot(t_end, df["SoftP4_MA10_Causal"].values, color="#7F1D1D", lw=1.5, ls="--", label="Causal MA10(SoftP4)")
        ax4.axhline(0.75, color="#991B1B", ls=":", lw=0.9)
        ax4.axhline(0.50, color="#6B7280", ls=":", lw=0.8)
        ax4.set_ylabel("Soft-Voting\nScore")
        ax4.set_ylim(-0.02, 1.08)
        if np.isfinite(t_b70):
            ax4.scatter([t_b70], [0.70], marker="o", s=55, color="#F97316", edgecolor="k", zorder=6, label=f"SoftP4>=0.70 T5 ({t_b70:.0f} s)")
        if np.isfinite(t_b75):
            ax4.scatter([t_b75], [0.75], marker="*", s=120, color="#B91C1C", edgecolor="k", zorder=7, label=f"SoftP4>=0.75 T5 ({t_b75:.0f} s)")
        if np.isfinite(t_bcus):
            ax4.scatter([t_bcus], [0.92], marker="p", s=65, color="#1D4ED8", edgecolor="k", zorder=6, label=f"SoftP4 CUSUM ({t_bcus:.0f} s)")
        ax4.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.88, fontsize=7.8)

        ax5 = axes[4]
        ax5.bar(t, np.nan_to_num(df["HardP4"].values, nan=0.0), width=1.0, align="edge", color="#EF4444", alpha=0.55, label="HardP4 (Stage IV Share)")
        ax5.axhline(0.50, color="#374151", ls=":", lw=0.9)
        ax5.set_ylabel("HardP4\n(Share)")
        ax5.set_ylim(0, 1.08)
        ax5_r = ax5.twinx()
        ax5_r.plot(t_end, df["Coverage_01s"].values, color="#4B5563", lw=0.85, alpha=0.75, label="0.1-s Window Coverage")
        ax5_r.set_ylabel("Coverage\n(Win/10)", color="#4B5563")
        ax5_r.set_ylim(0, 1.15)
        if np.isfinite(t_a5):
            ax5.scatter([t_a5], [0.85], marker="*", s=120, color="#DC2626", edgecolor="k", zorder=7, label=f"HardP4>0.50 T5 ({t_a5:.0f} s)")
        h5, l5 = ax5.get_legend_handles_labels()
        h5r, l5r = ax5_r.get_legend_handles_labels()
        ax5.legend(h5 + h5r, l5 + l5r, loc="upper left", ncol=3, frameon=True, framealpha=0.88, fontsize=8.0)

        ax6 = axes[5]
        ax6.plot(t_end, df["Index_I_Gated50"].values, color="#D97706", lw=1.1, label=r"Gated $I = P_{IV}/(P_{III}+P_{IV})$ ($P_{III}+P_{IV}\geq 0.5$)")
        ax6.plot(t_end, df["Index_D_P4minusP3"].values, color="#1E3A8A", lw=1.1, label="$D = P_{IV} - P_{III}$")
        ax6.axhline(0.0, color="#6B7280", ls=":", lw=0.8)
        ax6.axhline(0.40, color="#1E3A8A", ls="--", lw=0.7, alpha=0.6)
        ax6.set_ylabel("Transition\nIndices")
        ax6.set_ylim(-1.05, 1.10)
        ax6.set_xlabel("Loading Time (s)  [Online markers at $t_{end} = s + 1$; shaded gray = $<50\\%\\,\\sigma_p$]")
        if np.isfinite(t_cI):
            ax6.scatter([t_cI], [0.70], marker="d", s=60, color="#F59E0B", edgecolor="k", zorder=6, label=f"Index I>=0.70 T5 ({t_cI:.0f} s)")
        if np.isfinite(t_cD):
            ax6.scatter([t_cD], [0.40], marker="s", s=55, color="#1D4ED8", edgecolor="k", zorder=6, label=f"Index D>=0.40 T5 ({t_cD:.0f} s)")
        ax6.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.88, fontsize=7.8)

        fig.subplots_adjust(top=0.945, bottom=0.045, left=0.08, right=0.92)
        save_multi_format(fig, fig_dir, f"Diag_{idx:02d}_{code}")


def draw_normalized_timeline(bundle: dict, fig_dir: Path):
    setup_tnr_style()
    metas = bundle["metas_by_code"]
    df_retro = bundle["df_retro"]
    df_onl_trad = bundle["df_onl_trad"]
    df_toc = bundle["df_toc"]

    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    y_pos = np.arange(len(SPEC_ORDER))[::-1].astype(float)

    ax.axvspan(0, 50, color="#F3F4F6", alpha=0.85, zorder=0)
    ax.axvline(50, color="#9CA3AF", ls=":", lw=1.1, zorder=1)
    ax.axvline(100, color="#111827", ls="-", lw=1.8, zorder=2)
    ax.axvspan(100, 106, color="#FEE2E2", alpha=0.35, zorder=0)

    ax.text(
        25, 5.45, "Low-stress zone (<50% $\\sigma_p$)\nAll online TOC-VC T=5s: 0/6 triggers",
        ha="center", va="top", fontsize=8.8, style="italic", color="#4B5563",
    )
    ax.text(103.0, 5.45, "Post-\npeak", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#991B1B")

    for i, code in enumerate(SPEC_ORDER):
        y = y_pos[i]
        m = metas[code]
        tp = m["Peak_Time_s"]
        p_vis = 100.0 * m["CCD_Visible_s"] / tp
        p_ej = 100.0 * m["CCD_Ejection_s"] / tp
        p_sp = 100.0 * m["CCD_Spall_s"] / tp

        ax.hlines(y, 0, 100, color="#CBD5E1", lw=1.6, zorder=1)
        ax.hlines(y, p_ej, 100, color="#C4B5FD", lw=5.5, alpha=0.75, zorder=2)
        ax.hlines(y + 0.24, 0, 100, color="#E5E7EB", lw=0.6, ls="--", zorder=1)
        ax.hlines(y - 0.24, 0, 100, color="#E5E7EB", lw=0.6, ls="--", zorder=1)

        if abs(m["CCD_Visible_s"] - m["CCD_Ejection_s"]) > 0.2:
            ax.scatter([p_vis], [y], marker="v", s=65, color="#0EA5E9", edgecolor="#0C4A6E", zorder=6)
        ax.scatter([p_ej], [y], marker="D", s=70, color="#16A34A", edgecolor="#14532D", zorder=7)
        ax.scatter([p_sp], [y], marker="s", s=60, color="#7C3AED", edgecolor="#3B0764", zorder=7)

        t_er = _lookup_time(df_retro, "Method_ID", "ER_R1_Exact3Regime_CP", code, "Time_s")
        t_kn = _lookup_time(df_retro, "Method_ID", "CumAE_R1_Kneedle", code, "Time_s")
        t_bd = _lookup_time(df_retro, "Method_ID", "B_R1_MainSustainedDrop_Onset", code, "Time_s")

        retro_notes = []
        if np.isfinite(t_er):
            ax.scatter([100.0 * t_er / tp], [y + 0.24], marker="X", s=72, color="#06B6D4", edgecolor="#0E7490", zorder=8)
        else:
            retro_notes.append("ER")
        if np.isfinite(t_kn):
            ax.scatter([100.0 * t_kn / tp], [y + 0.24], marker="^", s=72, color="#2563EB", edgecolor="#1E3A8A", zorder=8)
        else:
            retro_notes.append("CumAE")
        if np.isfinite(t_bd):
            ax.scatter([100.0 * t_bd / tp], [y + 0.24], marker="o", s=68, color="#F59E0B", edgecolor="#78350F", zorder=8)
        else:
            retro_notes.append("b-drop")

        t_hp = _lookup_time(df_toc, "Method_ID", "A_HardP4_gt0.50_T5s", code, "Confirm_Time_All_s")
        t_s75 = _lookup_time(df_toc, "Method_ID", "B1_SoftP4_ge0.75_T5s", code, "Confirm_Time_All_s")
        t_cus = _lookup_time(df_toc, "Method_ID", "B5_SoftP4_CUSUM_d0.20_h2.5", code, "Confirm_Time_All_s")
        t_on_cum = _lookup_time(df_onl_trad, "Method_ID", "Online_CumAE_m3x_T5s", code, "Confirm_Time_PrePeak_s")

        if np.isfinite(t_hp):
            p_hp = 100.0 * t_hp / tp
            ax.scatter([p_hp], [y - 0.24], marker="*", s=165, color="#FCA5A5", edgecolor="#991B1B", lw=0.9, zorder=8)
            if not np.isfinite(t_s75) or abs(t_hp - t_s75) > 5.0:
                ax.text(p_hp, y - 0.43, f"{t_hp:.0f}s", ha="center", va="top", fontsize=7.6, color="#991B1B")
        if np.isfinite(t_s75):
            p_s75 = 100.0 * t_s75 / tp
            ax.scatter([p_s75], [y - 0.24], marker="*", s=185, color="#DC2626", edgecolor="#450A0A", lw=0.9, zorder=9)
            dx_lbl = -1.8 if p_s75 > 95.0 else 0.0
            ax.text(p_s75 + dx_lbl, y - 0.43, f"{t_s75:.0f}s", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#991B1B")
        if np.isfinite(t_cus):
            ax.scatter([100.0 * t_cus / tp], [y - 0.14], marker="p", s=55, color="#1D4ED8", edgecolor="#1E3A8A", alpha=0.9, zorder=7)
        if np.isfinite(t_on_cum):
            ax.scatter([100.0 * t_on_cum / tp], [y - 0.34], marker="^", s=45, facecolors="none", edgecolors="#1D4ED8", lw=1.2, zorder=7)

        r_txt = f"Peak: {tp:.1f} s | Ej: {m['CCD_Ejection_s']:.1f} s"
        if retro_notes:
            r_txt += f"\nRetro unid.: {', '.join(retro_notes)}"
        ax.text(107.2, y, r_txt, va="center", ha="left", fontsize=8.0, color="#374151")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([SPEC_LABELS[c] for c in SPEC_ORDER], fontsize=9.5)
    ax.set_xlim(0, 106)
    ax.set_ylim(-0.65, 5.65)
    ax.set_xticks([0, 20, 40, 50, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "50%", "60%", "80%", "100%\n(Peak)"])
    ax.set_xlabel("Normalized Loading Time Relative to Peak Stress ($t / t_{\\mathrm{p}}$, %)", fontsize=11.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.30)

    legend_handles = [
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#06B6D4", markeredgecolor="#0E7490", markersize=8, label="[Retro. Pre-Peak] ER 3-Regime CP"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#2563EB", markeredgecolor="#1E3A8A", markersize=8, label="[Retro. Pre-Peak] Cumul. AE Kneedle"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#F59E0B", markeredgecolor="#78350F", markersize=8, label="[Retro. Pre-Peak] b-Value Drop Onset"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FCA5A5", markeredgecolor="#991B1B", markersize=11, label="[Online Causal] TOC-VC HardP4>0.50 (T=5s)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#DC2626", markeredgecolor="#450A0A", markersize=12, label="[Online Causal] TOC-VC SoftP4>=0.75 (T=5s)"),
        Line2D([0], [0], marker="p", color="w", markerfacecolor="#1D4ED8", markeredgecolor="#1E3A8A", markersize=7.5, label="[Online Causal] TOC-VC SoftP4 CUSUM"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="none", markeredgecolor="#1D4ED8", markeredgewidth=1.2, markersize=7, label="[Online Causal] Cumul. AE 3x (T=5s)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#16A34A", markeredgecolor="#14532D", markersize=7.5, label="[CCD] 1st Particle Ejection"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#7C3AED", markeredgecolor="#3B0764", markersize=7.0, label="[CCD] 1st Slab Spalling (v = S-D Buckling)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 1.22), ncol=3, frameon=True, framealpha=0.95, fontsize=8.2)
    fig.suptitle(
        "Normalized Timeline: Retrospective Pre-Peak AE Precursors vs. Causal Online TOC-VC",
        fontsize=11.0, fontweight="bold", y=0.98,
    )

    fig.subplots_adjust(right=0.80, top=0.76, bottom=0.10)
    save_multi_format(fig, fig_dir, "Fig_Normalized_Timeline")


def draw_relative_to_ejection(bundle: dict, fig_dir: Path):
    setup_tnr_style()
    metas = bundle["metas_by_code"]
    df_retro = bundle["df_retro"]
    df_onl_trad = bundle["df_onl_trad"]
    df_toc = bundle["df_toc"]

    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    y_pos = np.arange(len(SPEC_ORDER))[::-1].astype(float)

    ax.axvspan(-245, 0, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axvspan(0, 155, color="#FEF2F2", alpha=0.45, zorder=0)
    ax.axvline(0.0, color="#15803D", ls="--", lw=1.8, zorder=2)

    ax.text(
        -122, 5.48, "$\\leftarrow$ Earlier than 1st Ejection (Lead: $t_{\\mathrm{method}} - t_{\\mathrm{ej}} < 0$, $\\Delta t > 0$)",
        ha="center", va="top", fontsize=9.0, fontweight="bold", color="#166534",
    )
    ax.text(
        77, 5.48, "Later than 1st Ejection (Lag: $t_{\\mathrm{method}} - t_{\\mathrm{ej}} > 0$, $\\Delta t < 0$) $\\rightarrow$",
        ha="center", va="top", fontsize=9.0, fontweight="bold", color="#991B1B",
    )

    for i, code in enumerate(SPEC_ORDER):
        y = y_pos[i]
        m = metas[code]
        t_ej = m["CCD_Ejection_s"]
        dx_sp = m["CCD_Spall_s"] - t_ej
        dx_pk = m["Peak_Time_s"] - t_ej
        dx_vis = m["CCD_Visible_s"] - t_ej

        ax.hlines(y, -240, dx_pk, color="#CBD5E1", lw=1.4, zorder=1)
        ax.hlines(y, 0.0, dx_pk, color="#C4B5FD", lw=5.0, alpha=0.70, zorder=2)
        if abs(dx_vis) > 0.2:
            ax.scatter([dx_vis], [y], marker="v", s=65, color="#0EA5E9", edgecolor="#0C4A6E", zorder=6)
        ax.scatter([dx_sp], [y], marker="s", s=60, color="#7C3AED", edgecolor="#3B0764", zorder=7)
        ax.scatter([dx_pk], [y], marker="|", s=180, color="#111827", lw=2.4, zorder=7)
        ax.text(dx_pk + 3.0, y, f"Peak (+{dx_pk:.1f}s)", va="center", ha="left", fontsize=7.8, color="#111827")

        t_er = _lookup_time(df_retro, "Method_ID", "ER_R1_Exact3Regime_CP", code, "Time_s")
        t_kn = _lookup_time(df_retro, "Method_ID", "CumAE_R1_Kneedle", code, "Time_s")
        t_bd = _lookup_time(df_retro, "Method_ID", "B_R1_MainSustainedDrop_Onset", code, "Time_s")

        if np.isfinite(t_er):
            ax.scatter([t_er - t_ej], [y + 0.23], marker="X", s=72, color="#06B6D4", edgecolor="#0E7490", zorder=8)
        if np.isfinite(t_kn):
            ax.scatter([t_kn - t_ej], [y + 0.23], marker="^", s=72, color="#2563EB", edgecolor="#1E3A8A", zorder=8)
        if np.isfinite(t_bd):
            ax.scatter([t_bd - t_ej], [y + 0.23], marker="o", s=68, color="#F59E0B", edgecolor="#78350F", zorder=8)

        t_hp = _lookup_time(df_toc, "Method_ID", "A_HardP4_gt0.50_T5s", code, "Confirm_Time_All_s")
        t_s75 = _lookup_time(df_toc, "Method_ID", "B1_SoftP4_ge0.75_T5s", code, "Confirm_Time_All_s")
        t_cus = _lookup_time(df_toc, "Method_ID", "B5_SoftP4_CUSUM_d0.20_h2.5", code, "Confirm_Time_All_s")
        t_on_cum = _lookup_time(df_onl_trad, "Method_ID", "Online_CumAE_m3x_T5s", code, "Confirm_Time_PrePeak_s")

        if np.isfinite(t_hp):
            dx_hp = t_hp - t_ej
            ax.scatter([dx_hp], [y - 0.23], marker="*", s=165, color="#FCA5A5", edgecolor="#991B1B", lw=0.9, zorder=8)
            if not np.isfinite(t_s75) or abs(t_hp - t_s75) > 5.0:
                ax.text(dx_hp, y - 0.42, f"{dx_hp:+.0f}s", ha="center", va="top", fontsize=7.6, color="#991B1B")
        if np.isfinite(t_s75):
            dx_75 = t_s75 - t_ej
            ax.scatter([dx_75], [y - 0.23], marker="*", s=185, color="#DC2626", edgecolor="#450A0A", lw=0.9, zorder=9)
            ax.text(dx_75, y - 0.42, f"{dx_75:+.1f}s", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#991B1B")
        if np.isfinite(t_cus):
            ax.scatter([t_cus - t_ej], [y - 0.12], marker="p", s=55, color="#1D4ED8", edgecolor="#1E3A8A", zorder=7)
        if np.isfinite(t_on_cum):
            ax.scatter([t_on_cum - t_ej], [y - 0.34], marker="^", s=45, facecolors="none", edgecolors="#1D4ED8", lw=1.2, zorder=7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([SPEC_LABELS[c] for c in SPEC_ORDER], fontsize=9.5)
    ax.set_xlim(-245, 165)
    ax.set_ylim(-0.65, 5.65)
    ax.set_xlabel(
        "Time Offset Relative to CCD 1st Particle Ejection ($t_{\\mathrm{method}} - t_{\\mathrm{ejection}}$, s)",
        fontsize=10.5,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.30)

    legend_handles = [
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#06B6D4", markeredgecolor="#0E7490", markersize=8, label="[Retro. Pre-Peak] ER 3-Regime CP"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#2563EB", markeredgecolor="#1E3A8A", markersize=8, label="[Retro. Pre-Peak] Cumul. AE Kneedle"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#F59E0B", markeredgecolor="#78350F", markersize=8, label="[Retro. Pre-Peak] b-Value Drop Onset"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FCA5A5", markeredgecolor="#991B1B", markersize=11, label="[Online Causal] TOC-VC HardP4>0.50 (T=5s)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#DC2626", markeredgecolor="#450A0A", markersize=12, label="[Online Causal] TOC-VC SoftP4>=0.75 (T=5s)"),
        Line2D([0], [0], marker="p", color="w", markerfacecolor="#1D4ED8", markeredgecolor="#1E3A8A", markersize=7.5, label="[Online Causal] TOC-VC SoftP4 CUSUM"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="none", markeredgecolor="#1D4ED8", markeredgewidth=1.2, markersize=7, label="[Online Causal] Cumul. AE 3x (T=5s)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#7C3AED", markeredgecolor="#3B0764", markersize=7.0, label="[CCD] 1st Slab Spalling (v = S-D Buckling)"),
        Line2D([0], [0], color="#15803D", ls="--", lw=1.8, label="0 s = CCD 1st Particle Ejection"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 1.22), ncol=3, frameon=True, framealpha=0.95, fontsize=8.2)
    fig.suptitle(
        "Timing Offset Relative to First Particle Ejection ($t_{\\mathrm{method}} - t_{\\mathrm{ejection}}$)",
        fontsize=11.0, fontweight="bold", y=0.98,
    )

    fig.subplots_adjust(top=0.76, bottom=0.10, left=0.14, right=0.96)
    save_multi_format(fig, fig_dir, "Fig_Relative_To_Ejection")


def draw_sustained_episodes_chart(bundle: dict, fig_dir: Path):
    setup_tnr_style()
    metas = bundle["metas_by_code"]
    df_ep = bundle["df_ep"]

    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    y_pos = np.arange(len(SPEC_ORDER))[::-1].astype(float)

    ax.axvspan(0, 50, color="#F3F4F6", alpha=0.80, zorder=0)
    ax.axvline(50, color="#9CA3AF", ls=":", lw=1.1, zorder=1)
    ax.axvline(100, color="#111827", ls="-", lw=1.8, zorder=2)
    ax.axvspan(100, 108, color="#FEE2E2", alpha=0.35, zorder=0)

    style_map = {
        "HardP4_gt0.50": (0.20, 0.16, "#FCA5A5", "#DC2626"),
        "SoftP4_ge0.70": (0.00, 0.16, "#FB923C", "#C2410C"),
        "SoftP4_ge0.75": (-0.20, 0.16, "#B91C1C", "#450A0A"),
    }

    for i, code in enumerate(SPEC_ORDER):
        y = y_pos[i]
        m = metas[code]
        tp = m["Peak_Time_s"]
        p_vis = 100.0 * m["CCD_Visible_s"] / tp
        p_ej = 100.0 * m["CCD_Ejection_s"] / tp
        p_sp = 100.0 * m["CCD_Spall_s"] / tp

        ax.hlines(y, 0, 108, color="#E2E8F0", lw=1.0, zorder=1)
        if abs(m["CCD_Visible_s"] - m["CCD_Ejection_s"]) > 0.2:
            ax.vlines(p_vis, y - 0.34, y + 0.34, colors="#0EA5E9", linestyles=":", lw=1.3, zorder=4)
        ax.vlines(p_ej, y - 0.34, y + 0.34, colors="#16A34A", linestyles="--", lw=1.6, zorder=4)
        ax.vlines(p_sp, y - 0.34, y + 0.34, colors="#7C3AED", linestyles="-.", lw=1.5, zorder=4)

        sub_sp = df_ep[df_ep["Specimen"] == code]
        for crit, (dy, h_bar, fc, ec) in style_map.items():
            ep_c = sub_sp[sub_sp["Criterion"] == crit]
            for _, r in ep_c.iterrows():
                x0 = 100.0 * r["Start_s"] / tp
                x1 = min(108.0, 100.0 * r["End_s"] / tp)
                w = max(0.55, x1 - x0)
                ax.barh(y + dy, w, left=x0, height=h_bar, color=fc, edgecolor=ec, lw=0.7, alpha=0.90, zorder=5)
                if r["Duration_s"] >= 5 and r["Start_s"] >= 30:
                    ax.scatter([x0], [y + dy], marker="^", s=26, facecolors="white", edgecolors=ec, lw=0.8, zorder=6)
                if bool(r["Is_First_Online_T5_Confirm"]):
                    xc = 100.0 * r["Online_Confirm_T5_s"] / tp
                    ax.scatter([xc], [y + dy], marker="*", s=110, color="#FDE047", edgecolor="#111827", lw=0.8, zorder=7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([SPEC_LABELS[c] for c in SPEC_ORDER], fontsize=9.5)
    ax.set_xlim(0, 108)
    ax.set_ylim(-0.60, 5.60)
    ax.set_xticks([0, 20, 40, 50, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "50%", "60%", "80%", "100%\n(Peak)"])
    ax.set_xlabel("Normalized Loading Time ($t / t_{\\mathrm{p}}$, %)  [All sustained runs >= 3 s shown]", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.28)

    handles = [
        Patch(facecolor="#FCA5A5", edgecolor="#DC2626", label="Top track: HardP4 > 0.50 (>=3 s runs)"),
        Patch(facecolor="#FB923C", edgecolor="#C2410C", label="Mid track: SoftP4 >= 0.70 (>=3 s runs)"),
        Patch(facecolor="#B91C1C", edgecolor="#450A0A", label="Bottom track: SoftP4 >= 0.75 (>=3 s runs)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="white", markeredgecolor="#111827", markersize=6.5, label="Episode Onset (>=5 s)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FDE047", markeredgecolor="#111827", markersize=11, label="First Online Confirmation ($T=5$ s, $t_{end}=s+1$)"),
        Line2D([0], [0], color="#16A34A", ls="--", lw=1.6, label="CCD 1st Particle Ejection"),
        Line2D([0], [0], color="#7C3AED", ls="-.", lw=1.5, label="CCD 1st Slab Spalling (blue ':' = S-D Buckling)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 1.21), ncol=3, frameon=True, framealpha=0.95, fontsize=8.3)
    fig.suptitle(
        "Sustained Stage IV Episodes (>=3 s): Mid-Loading Transients vs. Pre-Failure Lock-In",
        fontsize=11.0, fontweight="bold", y=0.98,
    )

    fig.subplots_adjust(top=0.76, bottom=0.11, left=0.14, right=0.96)
    save_multi_format(fig, fig_dir, "Fig_Sustained_StageIV_Episodes")


def generate_all_figures(bundle: dict, fig_dir: Path):
    draw_individual_diagnostic_figures(bundle, fig_dir)
    draw_normalized_timeline(bundle, fig_dir)
    draw_relative_to_ejection(bundle, fig_dir)
    draw_sustained_episodes_chart(bundle, fig_dir)


if __name__ == "__main__":
    import joblib
    from config import RESULTS_DIR
    bpath = RESULTS_DIR / "main5b_precursor_comparison" / "plot_bundle.pkl"
    fdir = RESULTS_DIR / "main5b_precursor_comparison" / "figures"
    b = joblib.load(bpath)
    generate_all_figures(b, fdir)
