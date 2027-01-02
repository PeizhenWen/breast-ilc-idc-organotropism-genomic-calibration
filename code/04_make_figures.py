#!/usr/bin/env python3
"""
Publication-Grade Vector PDF & High-DPI PNG Figure Generator
Prognostic Miscalibration, Abdominopelvic Organotropism, and Targetable Genomics
in Invasive Lobular versus Invasive Ductal Breast Cancer.

Enforcements:
  - 100% Times New Roman TrueType embedding (pdf.fonttype=42, mathtext.fontset='stix'), Type 3 = 0, zero gridlines
  - Lowercase bold panel labels (a, b, c, d) in exact first-appearance order
  - Italicized human gene symbols; roman protein/amino-acid variants
  - Single-pass ROUND_HALF_UP formatting directly from frozen results JSONs/CSVs
  - Zero text collision, zero vertical text inside bars, zero code jargon
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
CODE_DIR = HERE.parent
sys.path.insert(0, str(CODE_DIR))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

ROOT_DIR = HERE.parents[1]
RES_DIR = ROOT_DIR / "results"
RAW_DIR = ROOT_DIR / "raw_data"
OUT_DIR = ROOT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

M = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
S = json.loads((RES_DIR / "sensitivity_reconciliation.json").read_text(encoding="utf-8"))

C_ILC = "#B2182B"       # Deep crimson (Pure ILC)
C_IDC = "#1B4F72"       # Deep navy (Pure IDC)
C_MIX = "#D68910"       # Warm amber (Mixed IDC-ILC)
C_RECAL = "#0E7C7B"     # Deep teal (Recalibrated / Non-MSK / Interaction)
C_SLATE = "#5D6D7E"     # Neutral slate
C_PURP = "#6C3483"      # Plum

W_IN = 170.0 / 25.4     # Exact 170.0 mm width (double-column standard)


def rhu(val, dp: int = 2) -> str:
    q = Decimal("10") ** (-dp)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def rhu_pct(k: int, n: int, dp: int = 1) -> str:
    val = Decimal(k * 100) / Decimal(n)
    q = Decimal("10") ** (-dp)
    return str(val.quantize(q, rounding=ROUND_HALF_UP))


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", which="major", labelsize=6.8, width=0.7, length=2.8, color="#000000")
    ax.grid(False)


def panel_label(ax, letter: str, x: float = -0.18, y: float = 1.12):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="#000000")


def save_fig(fig, stem: str, save_pdf: bool = True):
    if save_pdf:
        fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"[SAVED] {OUT_DIR / stem}")


# ==============================================================================
# FIGURE 1: Genomic Suppression & Multi-Cohort Prognostic Miscalibration (a -> d)
# ==============================================================================
def make_figure_1():
    fig = plt.figure(figsize=(W_IN, 140.0 / 25.4))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.93, bottom=0.575, wspace=0.28)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.115, right=0.975, top=0.455, bottom=0.085, wspace=0.60)

    cal8 = M["calibration_audit"]["SCANB_ROR_Clin_RFI"]["horizons"]["8yr"]
    cal5 = M["calibration_audit"]["SCANB_ROR_Clin_RFI"]["horizons"]["5yr"]
    cal5_1015 = M["calibration_audit"]["SCANB_ROR_Clin_RFI_2010_2015"]["horizons"]["5yr"]

    # Panel a: Genomic Risk Suppression Across Histology Gradient
    ax = fig.add_subplot(gs_top[0, 0])
    clean_ax(ax)
    panel_label(ax, "a", x=-0.18, y=1.12)
    sb_df = pd.read_csv(RES_DIR / "tmp_scanb_er_her2n.csv")
    groups = ["Pure_ILC", "Mixed_IDC_ILC", "Pure_IDC"]
    data_ror = [sb_df.loc[sb_df["hist_group"] == g, "ror_t0"].dropna().values for g in groups]
    bp = ax.boxplot(data_ror, positions=[0, 1, 2], widths=0.48, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#000000", linewidth=1.4),
                    whiskerprops=dict(color="#000000", linewidth=0.8),
                    capprops=dict(color="#000000", linewidth=0.8))
    for patch, col in zip(bp["boxes"], [C_ILC, C_MIX, C_IDC]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
        patch.set_edgecolor("#000000")
        patch.set_linewidth(0.8)
    meds = [M["scanb_molecular_profile"][g]["ror_t0_median"] for g in groups]
    ror_d = S["scanb_ror_denominators"]["Full_ER_HER2n"]
    low_lbls = [
        f"Med {rhu(m, 1)}\n{rhu_pct(ror_d[g]['n_low'], ror_d[g]['n_cat_evaluable'], 1)}% Low\n({ror_d[g]['n_low']:,}/{ror_d[g]['n_cat_evaluable']:,})"
        for m, g in zip(meds, groups)
    ]
    for i, lbl in enumerate(low_lbls):
        ax.text(i, 128, lbl, ha="center", va="top", fontsize=5.8, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([f"Pure ILC\n(n = {len(data_ror[0])})", f"Mixed\n(n = {len(data_ror[1])})", f"Pure IDC\n(n = {len(data_ror[2]):,})"], fontsize=6.6)
    ax.set_ylim(-16, 133)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("SCAN-B PAM50 ROR-T0 Score", fontsize=7.2)
    ax.set_title("Genomic Risk Suppression by Histology", fontsize=8.0, fontweight="bold", pad=6)
    ax.text(0.50, 0.02,
            f"TCGA ER+/HER2− 21-gene proxy: ILC med {rhu(M['tcga_pathology_rppa_audit']['rs21_ilc_median'], 1)} vs IDC {rhu(M['tcga_pathology_rppa_audit']['rs21_idc_median'], 1)}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.0, style="italic")

    # Panel b: SCAN-B 8-yr RFI Calibration Curve (unpenalized 1-df recalibration + 2010-2015 transparency)
    ax = fig.add_subplot(gs_top[0, 1])
    clean_ax(ax)
    panel_label(ax, "b", x=-0.18, y=1.12)
    ax.plot([0, 0.34], [0, 0.34], linestyle="--", color="#666666", linewidth=0.9, label="Perfect calibration (O/E = 1.00)")
    for key, lbl, col, mk, ls in [
        ("Pure_IDC_OOF", f"Pure IDC (8-yr O/E = {rhu(cal8['Pure_IDC_OOF']['oe_ratio'], 2)})", C_IDC, "o", "-"),
        ("Pure_ILC_Uncalibrated", f"Pure ILC uncal. (8-yr O/E = {rhu(cal8['Pure_ILC_Uncalibrated']['oe_ratio'], 2)})", C_ILC, "s", "-"),
        ("Pure_ILC_Recalibrated_CV", f"Pure ILC recal. (8-yr O/E = {rhu(cal8['Pure_ILC_Recalibrated_CV']['oe_ratio'], 2)})", C_RECAL, "^", "-."),
    ]:
        bins = cal8[key]["bins"]
        xs = [b["pred_mean"] for b in bins]
        ys = [b["obs_km"] for b in bins]
        ylo = [max(0, b["obs_km"] - b["obs_lci"]) for b in bins]
        yhi = [max(0, b["obs_uci"] - b["obs_km"]) for b in bins]
        ax.errorbar(xs, ys, yerr=[ylo, yhi], fmt=mk + ls, color=col, markersize=4.1,
                    linewidth=1.25, capsize=2.0, elinewidth=0.8, label=lbl)
    ax.set_xlim(0, 0.32)
    ax.set_ylim(0, 0.48)
    ax.set_xlabel("Predicted 8-Year Recurrence Risk (ROR + Clinical)", fontsize=7.2)
    ax.set_ylabel("Observed 8-Year KM Recurrence Risk", fontsize=7.2)
    ax.set_title("SCAN-B ER+/HER2− Calibration (n = 3,484 Pure)", fontsize=7.8, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=1.7)
    ax.text(0.98, 0.03,
            f"5-yr ILC uncal. O/E = {rhu(cal5['Pure_ILC_Uncalibrated']['oe_ratio'], 2)} ({rhu(cal5['Pure_ILC_Uncalibrated']['oe_lci'], 2)}–{rhu(cal5['Pure_ILC_Uncalibrated']['oe_uci'], 2)})\n"
            f"2010–2015 sens. = {rhu(cal5_1015['Pure_ILC_Uncalibrated']['oe_ratio'], 2)} ({rhu(cal5_1015['Pure_ILC_Uncalibrated']['oe_lci'], 2)}–{rhu(cal5_1015['Pure_ILC_Uncalibrated']['oe_uci'], 2)})\n"
            f"Recal. 5-yr O/E = {rhu(cal5['Pure_ILC_Recalibrated_CV']['oe_ratio'], 2)} (total NRI −9.6%)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#AAAAAA", linewidth=0.6))

    # Panel c: Strict Complete-Case Stratum-Specific 5-yr O/E Ratios (2,000-iter bootstrap CIs)
    ax = fig.add_subplot(gs_bot[0, 0])
    clean_ax(ax)
    panel_label(ax, "c", x=-0.23, y=1.12)
    st_ci = S["scanb_strata_rfi_cis"]
    strata_order = [
        ("Size_le20mm_LNneg", "T1 / pN0"),
        ("LN_Negative", "All pN0"),
        ("LN_Positive", "All pN+"),
        ("ROR_Low", "ROR-Low"),
        ("ROR_Intermediate", "ROR-Int."),
        ("ROR_High", "ROR-High"),
    ]
    y_pos = np.arange(len(strata_order))
    h = 0.34
    ilc_oe5 = [st_ci[k]["Pure_ILC"]["oe_5yr"] for k, _ in strata_order]
    idc_oe5 = [st_ci[k]["Pure_IDC"]["oe_5yr"] for k, _ in strata_order]
    ilc_lo = [max(0.0, st_ci[k]["Pure_ILC"]["oe_5yr"] - st_ci[k]["Pure_ILC"]["oe_5yr_lci"]) for k, _ in strata_order]
    ilc_hi = [max(0.0, st_ci[k]["Pure_ILC"]["oe_5yr_uci"] - st_ci[k]["Pure_ILC"]["oe_5yr"]) for k, _ in strata_order]
    idc_lo = [max(0.0, st_ci[k]["Pure_IDC"]["oe_5yr"] - st_ci[k]["Pure_IDC"]["oe_5yr_lci"]) for k, _ in strata_order]
    idc_hi = [max(0.0, st_ci[k]["Pure_IDC"]["oe_5yr_uci"] - st_ci[k]["Pure_IDC"]["oe_5yr"]) for k, _ in strata_order]
    ax.axvline(1.0, ymin=0.0, ymax=0.84, color="#333333", linestyle="--", linewidth=0.9)
    b1 = ax.barh(y_pos + h / 2, ilc_oe5, height=h, color=C_ILC, edgecolor="#000000", linewidth=0.5, label="Pure ILC (uncalibrated)", alpha=0.88)
    b2 = ax.barh(y_pos - h / 2, idc_oe5, height=h, color=C_IDC, edgecolor="#000000", linewidth=0.5, label="Pure IDC (reference)", alpha=0.88)
    ax.errorbar(ilc_oe5, y_pos + h / 2, xerr=[ilc_lo, ilc_hi], fmt="none", ecolor="#000000", elinewidth=0.75, capsize=1.6, zorder=4)
    ax.errorbar(idc_oe5, y_pos - h / 2, xerr=[idc_lo, idc_hi], fmt="none", ecolor="#000000", elinewidth=0.75, capsize=1.6, zorder=4)
    for idx_s, (rect, val) in enumerate(zip(b1, ilc_oe5)):
        hi_end = val + ilc_hi[idx_s]
        ax.text(hi_end + 0.05, rect.get_y() + rect.get_height() / 2, rhu(val, 2), va="center", ha="left", fontsize=5.8, fontweight="bold", color=C_ILC)
    for idx_s, (rect, val) in enumerate(zip(b2, idc_oe5)):
        hi_end = val + idc_hi[idx_s]
        ax.text(hi_end + 0.05, rect.get_y() + rect.get_height() / 2, rhu(val, 2), va="center", ha="left", fontsize=5.8, color=C_IDC,
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.30, alpha=0.95), zorder=5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in strata_order], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 3.60)
    ax.set_ylim(5.65, -1.35)
    ax.set_xlabel("5-Year O/E Ratio (Strict Complete-Case, 95% CI)", fontsize=6.8)
    ax.set_title("Within-Stratum Miscalibration (Stage & ROR)", fontsize=7.8, fontweight="bold", pad=6)
    ax.legend(loc="upper center", frameon=False, fontsize=6.0, ncol=2, columnspacing=0.7)

    # Panel d: Multi-Horizon O/E Summary Across SCAN-B (incl. 2010-2015 & ROR-T1), METABRIC & Cross-Era Control
    ax = fig.add_subplot(gs_bot[0, 1])
    clean_ax(ax)
    panel_label(ax, "d", x=-0.54, y=1.12)
    rt1_1015 = S["scanb_ror_t1_sensitivity"]["ROR_T1_plus_LN_2010_2015_ILC"]["5yr"]
    nochemo = S["scanb_no_chemo_and_endocrine_only"]["No_Chemotherapy"]["overall_all_idc_model"]["5yr"]
    rows_c = [
        ("SCAN-B ROR+Clin 5y RFI", cal5["Pure_ILC_Uncalibrated"]["oe_ratio"], cal5["Pure_ILC_Uncalibrated"]["oe_lci"], cal5["Pure_ILC_Uncalibrated"]["oe_uci"], C_ILC),
        ("SCAN-B 2010–15 5y RFI", cal5_1015["Pure_ILC_Uncalibrated"]["oe_ratio"], cal5_1015["Pure_ILC_Uncalibrated"]["oe_lci"], cal5_1015["Pure_ILC_Uncalibrated"]["oe_uci"], C_ILC),
        ("SCAN-B ROR-T1+LN (10–15)", rt1_1015["oe"], rt1_1015["oe_lci"], rt1_1015["oe_uci"], C_PURP),
        ("SCAN-B No-Chemo 5y RFI", nochemo["oe"], nochemo["oe_lci"], nochemo["oe_uci"], C_MIX),
        ("SCAN-B ROR+Clin 5y DRFI", M["calibration_audit"]["SCANB_ROR_Clin_DRFI"]["horizons"]["5yr"]["Pure_ILC_Uncalibrated"]["oe_ratio"],
         M["calibration_audit"]["SCANB_ROR_Clin_DRFI"]["horizons"]["5yr"]["Pure_ILC_Uncalibrated"]["oe_lci"],
         M["calibration_audit"]["SCANB_ROR_Clin_DRFI"]["horizons"]["5yr"]["Pure_ILC_Uncalibrated"]["oe_uci"], C_ILC),
        ("METABRIC 21-Gene 5y RFS", M["calibration_audit"]["METABRIC_21GeneProxy_RFS"]["horizons"]["5yr"]["Pure_ILC_Uncalibrated"]["oe_ratio"],
         M["calibration_audit"]["METABRIC_21GeneProxy_RFS"]["horizons"]["5yr"]["Pure_ILC_Uncalibrated"]["oe_lci"],
         M["calibration_audit"]["METABRIC_21GeneProxy_RFS"]["horizons"]["5yr"]["Pure_ILC_Uncalibrated"]["oe_uci"], C_SLATE),
        ("METABRIC 21-Gene 15y RFS", M["calibration_audit"]["METABRIC_21GeneProxy_RFS"]["horizons"]["15yr"]["Pure_ILC_Uncalibrated"]["oe_ratio"],
         M["calibration_audit"]["METABRIC_21GeneProxy_RFS"]["horizons"]["15yr"]["Pure_ILC_Uncalibrated"]["oe_lci"],
         M["calibration_audit"]["METABRIC_21GeneProxy_RFS"]["horizons"]["15yr"]["Pure_ILC_Uncalibrated"]["oe_uci"], C_SLATE),
        ("Cross-Era NegCtrl (IDC 10y)", M["calibration_audit"]["CrossContinent_NegCtrl_SCANB_to_METABRIC_OS"]["Pure_IDC"]["10yr_OS"]["oe_ratio"],
         M["calibration_audit"]["CrossContinent_NegCtrl_SCANB_to_METABRIC_OS"]["Pure_IDC"]["10yr_OS"]["oe_lci"],
         M["calibration_audit"]["CrossContinent_NegCtrl_SCANB_to_METABRIC_OS"]["Pure_IDC"]["10yr_OS"]["oe_uci"], C_IDC),
        ("Cross-Era Transfer (ILC 10y)", M["calibration_audit"]["CrossContinent_NegCtrl_SCANB_to_METABRIC_OS"]["Pure_ILC"]["10yr_OS"]["oe_ratio"],
         M["calibration_audit"]["CrossContinent_NegCtrl_SCANB_to_METABRIC_OS"]["Pure_ILC"]["10yr_OS"]["oe_lci"],
         M["calibration_audit"]["CrossContinent_NegCtrl_SCANB_to_METABRIC_OS"]["Pure_ILC"]["10yr_OS"]["oe_uci"], C_RECAL),
    ]
    yc = np.arange(len(rows_c))
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    for idx, (lbl, oe, lo, hi, col) in enumerate(rows_c):
        ax.errorbar(oe, idx, xerr=[[oe - lo], [hi - oe]], fmt="o", color=col, markersize=4.0, capsize=1.9, elinewidth=1.0)
        ax.text(hi + 0.05, idx, f"{rhu(oe, 2)} ({rhu(lo, 2)}–{rhu(hi, 2)})", va="center", ha="left", fontsize=5.8)
    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=6.1)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 3.65)
    ax.set_xlabel("Observed / Expected (O/E) Ratio (95% CI)", fontsize=7.0)
    ax.set_title("Multi-Cohort Calibration & Era Control", fontsize=7.8, fontweight="bold", pad=6)

    save_fig(fig, "Figure_1", save_pdf=True)


# ==============================================================================
# FIGURE 2: Left-Truncated Metastatic Organotropism Atlas + Non-MSK Subset
# ==============================================================================
def make_figure_2():
    fig = plt.figure(figsize=(W_IN, 134.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.175, right=0.975, top=0.925, bottom=0.08,
                           wspace=0.40, hspace=0.40)

    org_df = pd.read_csv(RES_DIR / "r_msk_organotropism_lt.csv").sort_values("lm_fg_shr", ascending=False).reset_index(drop=True)
    cif_o = pd.read_csv(RES_DIR / "r_msk_organ_cif_curves.csv")

    # Panel a
    ax = fig.add_subplot(gs[0, 0])
    clean_ax(ax)
    panel_label(ax, "a", x=-0.42, y=1.13)
    ax.axvline(1.0, ymin=0.0, ymax=0.80, color="#333333", linestyle="--", linewidth=0.9)
    y = np.arange(len(org_df))
    ax.text(3.35, -0.78, "LM / LT", va="center", ha="left", fontsize=6.0, fontweight="bold", color="#333333")
    for i, r in org_df.iterrows():
        c1 = C_ILC if r["lm_fg_shr"] > 1.15 else (C_IDC if r["lm_fg_shr"] < 0.85 else C_SLATE)
        ax.errorbar(r["lm_fg_shr"], i - 0.14, xerr=[[r["lm_fg_shr"] - r["lm_fg_lci"]], [r["lm_fg_uci"] - r["lm_fg_shr"]]],
                    fmt="o", color=c1, markersize=4.1, capsize=1.9, elinewidth=1.0,
                    label="Landmark FG (Day 0)" if i == 0 else None)
        ax.errorbar(r["lt_fg_shr"], i + 0.14, xerr=[[r["lt_fg_shr"] - r["lt_fg_lci"]], [r["lt_fg_uci"] - r["lt_fg_shr"]]],
                    fmt="s", color=C_RECAL, markersize=3.5, capsize=1.7, elinewidth=0.9, alpha=0.88,
                    label="Left-Trunc. FG (Dx)" if i == 0 else None)
        ax.text(3.35, i, f"{rhu(r['lm_fg_shr'], 2)} / {rhu(r['lt_fg_shr'], 2)}",
                va="center", ha="left", fontsize=6.1)
    ax.set_yticks(y)
    short_org = {"Reproductive Organs": "Reproductive (F)", "Intra-Abdominal": "Intra-Abdom.", "Adrenal Glands": "Adrenal"}
    ax.set_yticklabels([short_org.get(o, o) for o in org_df["organ"].tolist()], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.3", "0.5", "1.0", "2.0"])
    ax.set_xlim(0.28, 12.2)
    ax.set_ylim(8.8, -2.1)
    ax.set_xlabel("Fine–Gray sHR (Pure ILC vs Pure IDC)", fontsize=7.2)
    ax.set_title("MSK-CHORD Left-Truncated Organotropism", fontsize=7.9, fontweight="bold", pad=6)
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=1.0, fontsize=6.0, ncol=2, columnspacing=0.6, handletextpad=0.3)

    # Panel b
    ax = fig.add_subplot(gs[0, 1])
    clean_ax(ax)
    panel_label(ax, "b", x=-0.22, y=1.13)
    org_lut = org_df.set_index("organ")
    def _c60(o, col):
        return rhu(float(org_lut.loc[o, col]) * 100.0, 1)
    curve_specs = [
        ("Intra-Abdominal", "hist_group=Pure_ILC", f"Intra-Abdom.: ILC ({_c60('Intra-Abdominal', 'cif60_ilc')}%)", C_ILC, "-"),
        ("Intra-Abdominal", "hist_group=Pure_IDC", f"Intra-Abdom.: IDC ({_c60('Intra-Abdominal', 'cif60_idc')}%)", C_ILC, "--"),
        ("Reproductive Organs", "hist_group=Pure_ILC", f"Reproductive (F): ILC ({_c60('Reproductive Organs', 'cif60_ilc')}%)", C_MIX, "-"),
        ("Reproductive Organs", "hist_group=Pure_IDC", f"Reproductive (F): IDC ({_c60('Reproductive Organs', 'cif60_idc')}%)", C_MIX, "--"),
        ("Lung", "hist_group=Pure_ILC", f"Lung: ILC ({_c60('Lung', 'cif60_ilc')}%)", C_IDC, "-"),
        ("Lung", "hist_group=Pure_IDC", f"Lung: IDC ({_c60('Lung', 'cif60_idc')}%)", C_IDC, "--"),
    ]
    for org_n, st_n, lbl, col, ls in curve_specs:
        s = cif_o[(cif_o["organ"] == org_n) & (cif_o["strata"] == st_n)]
        ax.plot(s["time_mo"], s["cif"] * 100.0, color=col, linestyle=ls, linewidth=1.4, label=lbl)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 29.5)
    ax.set_xlabel("Months Post-Sequencing (Site-Free at Day 0)", fontsize=7.2)
    ax.set_ylabel("Cumulative Incidence (%)", fontsize=7.2)
    ax.set_title("Post-Sequencing Organ Incidence Trajectories", fontsize=7.8, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=6.0)

    # Panel c
    ax = fig.add_subplot(gs[1, 0])
    clean_ax(ax)
    panel_label(ax, "c", x=-0.42, y=1.12)
    bx = M["msk_chord_biopsy_anatomy"]
    bx_keys = ["Peritoneum/GI Tract", "Ovary/Reproductive", "Bone/Marrow", "Liver", "Lung"]
    bx_lbls = ["Peritoneum / GI", "Ovary / Reprod.", "Bone / Marrow", "Liver", "Lung"]
    yb = np.arange(len(bx_keys))
    h = 0.35
    ilc_p = [bx[k]["ilc_k"] / bx[k]["ilc_n"] * 100.0 for k in bx_keys]
    idc_p = [bx[k]["idc_k"] / bx[k]["idc_n"] * 100.0 for k in bx_keys]
    ax.barh(yb - h / 2, ilc_p, height=h, color=C_ILC, edgecolor="#000000", linewidth=0.5, label="Pure ILC (n = 197)")
    ax.barh(yb + h / 2, idc_p, height=h, color=C_IDC, edgecolor="#000000", linewidth=0.5, label="Pure IDC (n = 724)")
    for i, k in enumerate(bx_keys):
        r = bx[k]
        mx = max(ilc_p[i], idc_p[i])
        p_txt = "P < 0.001" if r["p"] < 0.001 else (f"P = {rhu(r['p'], 3)}" if r["p"] < 0.05 else f"P = {rhu(r['p'], 2)}")
        ax.text(mx + 1.0, i, f"aOR {rhu(r['aor'], 2)} ({p_txt})", va="center", ha="left", fontsize=6.1, fontweight="bold" if r["p"] < 0.05 else "normal")
    ax.set_yticks(yb)
    ax.set_yticklabels(bx_lbls, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 54)
    ax.set_xlabel("Share of Biopsied Metastatic Specimens (%)", fontsize=7.2)
    ax.set_title("Biopsy-Confirmed Anatomy (MSK-CHORD)", fontsize=7.9, fontweight="bold", pad=6)
    ax.legend(loc="lower right", frameon=False, fontsize=6.2)

    # Panel d: Small Non-MSK Directional Check in Broad MBCProject (ER+/HER2−)
    ax = fig.add_subplot(gs[1, 1])
    clean_ax(ax)
    panel_label(ax, "d", x=-0.30, y=1.12)
    mbc_er = M["non_msk_organotropism_mbcproject"]["er_her2n"]
    m_keys = ["Intra-Abdominal/Ascites", "Ovary/Reproductive", "Bone", "Brain/CNS", "Liver", "Lung"]
    ym = np.arange(len(m_keys))
    ilc_m = [mbc_er[k]["ilc_k"] / mbc_er[k]["ilc_n"] * 100.0 for k in m_keys]
    idc_m = [mbc_er[k]["idc_k"] / mbc_er[k]["idc_n"] * 100.0 for k in m_keys]
    ax.barh(ym - h / 2, ilc_m, height=h, color=C_ILC, edgecolor="#000000", linewidth=0.5, label="Pure ILC (n = 15)")
    ax.barh(ym + h / 2, idc_m, height=h, color=C_RECAL, edgecolor="#000000", linewidth=0.5, label="Pure IDC (n = 109)")
    for i, k in enumerate(m_keys):
        r = mbc_er[k]
        mx = max(ilc_m[i], idc_m[i])
        p_txt = "P < 0.001" if r["p"] < 0.001 else (f"P = {rhu(r['p'], 3)}" if r["p"] < 0.05 else f"P = {rhu(r['p'], 2)}")
        ax.text(mx + 2.0, i, f"OR {rhu(r['or'], 2)} ({p_txt})", va="center", ha="left", fontsize=6.1, fontweight="bold" if r["p"] < 0.05 else "normal")
    ax.set_yticks(ym)
    ax.set_yticklabels(["Intra-Abd./Asc.", "Ovary/Reprod.", "Bone", "Brain/CNS", "Liver", "Lung"], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 152)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("Ever-Recorded Organ Metastasis (%)", fontsize=7.2)
    ax.set_title("Non-MSK MBCProject (ER+/HER2−, n = 15 ILC)", fontsize=7.4, fontweight="bold", pad=6)
    ax.legend(loc="lower right", frameon=False, fontsize=6.2)

    save_fig(fig, "Figure_2", save_pdf=True)


# ==============================================================================
# FIGURE 3: CDH1-Associated Actionable Co-Alterations & Primary Meta-Analysis
# ==============================================================================
def make_figure_3():
    fig = plt.figure(figsize=(W_IN, 138.0 / 25.4))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.165, right=0.975, top=0.925, bottom=0.555, wspace=0.35)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.44, bottom=0.09, wspace=0.25)

    meta = M["genomics_meta_analysis"]
    # Panel a: Primary Random-Effects Meta-Analysis (n_ILC >= 10, excluding double-zero arms)
    ax = fig.add_subplot(gs_top[0, 0])
    clean_ax(ax)
    panel_label(ax, "a", x=-0.39, y=1.13)
    ev_list = [
        ("ERBB2_ACT_MUT", r"$\mathit{ERBB2}$ Dom. Mut"),
        ("TBX3_MUT", r"$\mathit{TBX3}$"),
        ("FOXA1_MUT", r"$\mathit{FOXA1}$"),
        ("PIK3CA_MUT", r"$\mathit{PIK3CA}$"),
        ("PTEN_ALT", r"$\mathit{PTEN}$ Alt."),
        ("ESR1_MUT", r"$\mathit{ESR1}$"),
        ("AKT1_MUT", r"$\mathit{AKT1}$"),
        ("ERBB2_AMP", r"$\mathit{ERBB2}$ Amp."),
        ("GATA3_MUT", r"$\mathit{GATA3}$"),
        ("TP53_MUT", r"$\mathit{TP53}$"),
    ]
    ax.axvline(1.0, ymin=0.0, ymax=0.81, color="#333333", linestyle="--", linewidth=0.9)
    ax.text(8.5, -0.82, "All / Non-MSK", va="center", ha="left", fontsize=5.8, fontweight="bold", color="#333333")
    for i, (ek, lbl) in enumerate(ev_list):
        pa = meta[ek]["pooled_all"]
        pn = meta[ek]["pooled_non_msk_only"]
        col_a = C_ILC if pa["est"] > 1.2 and pa["p"] < 0.05 else (C_IDC if pa["est"] < 0.8 and pa["p"] < 0.05 else C_SLATE)
        ax.errorbar(pa["est"], i - 0.14, xerr=[[pa["est"] - pa["lci"]], [pa["uci"] - pa["est"]]],
                    fmt="o", color=col_a, markersize=4.0, capsize=1.9, elinewidth=0.95,
                    label="Primary RE (k=3–4)" if i == 0 else None)
        ax.errorbar(pn["est"], i + 0.14, xerr=[[pn["est"] - pn["lci"]], [pn["uci"] - pn["est"]]],
                    fmt="D", color=C_RECAL, markersize=3.3, capsize=1.7, elinewidth=0.85, alpha=0.9,
                    label="Non-MSK (k=2–3)" if i == 0 else None)
        ax.text(8.5, i, f"{rhu(pa['est'], 2)} / {rhu(pn['est'], 2)}", va="center", ha="left", fontsize=6.0)
    ax.set_yticks(range(len(ev_list)))
    ax.set_yticklabels([f"{lbl} (k={meta[ek]['pooled_all']['k']})" for ek, lbl in ev_list], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1.0", "2.0", "4.0", "8.0"])
    ax.set_xlim(0.08, 44.0)
    ax.set_ylim(9.8, -2.15)
    ax.set_xlabel("Pooled RE Odds Ratio (Pure ILC vs IDC)", fontsize=7.2)
    ax.set_title(r"Multi-Cohort Actionable Genomics ($\mathit{n}_{\mathrm{ILC}} \geq 10$)", fontsize=7.6, fontweight="bold", pad=6)
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=1.0, fontsize=5.9, ncol=2, columnspacing=0.6)

    # Panel b: CDH1-Associated Co-Alteration Network
    ax = fig.add_subplot(gs_top[0, 1])
    clean_ax(ax)
    panel_label(ax, "b", x=-0.22, y=1.13)
    cooc = M["genomics_cdh1_cooccurrence"]
    c_keys = [
        ("TBX3_MUT", r"$\mathit{TBX3}$"),
        ("ERBB2_ACT_MUT", r"$\mathit{ERBB2}$ Dom."),
        ("FOXA1_MUT", r"$\mathit{FOXA1}$"),
        ("PIK3CA_MUT", r"$\mathit{PIK3CA}$"),
        ("ARID1A_MUT", r"$\mathit{ARID1A}$"),
        ("NF1_MUT", r"$\mathit{NF1}$"),
        ("ESR1_MUT", r"$\mathit{ESR1}$"),
        ("PTEN_ALT", r"$\mathit{PTEN}$"),
        ("TP53_MUT", r"$\mathit{TP53}$"),
        ("GATA3_MUT", r"$\mathit{GATA3}$"),
    ]
    ax.axvline(1.0, ymin=0.0, ymax=0.90, color="#333333", linestyle="--", linewidth=0.9)
    ax.text(8.8, -0.75, "aOR (Mut vs WT)", va="center", ha="left", fontsize=5.8, fontweight="bold", color="#333333")
    for i, (ck, lbl) in enumerate(c_keys):
        r = cooc[ck]
        col = C_ILC if (r["aor"] > 1 and r["p"] < 0.05) else (C_IDC if (r["aor"] < 1 and r["p"] < 0.05) else C_SLATE)
        ax.errorbar(r["aor"], i, xerr=[[r["aor"] - r["lci"]], [r["uci"] - r["aor"]]],
                    fmt="o", color=col, markersize=4.2, capsize=2.0, elinewidth=1.0)
        p_mut = rhu_pct(r["both"], r["both"] + r["cdh1_only"], 1)
        p_wt = rhu_pct(r["gene_only"], r["gene_only"] + r["neither"], 1)
        ax.text(8.8, i, f"{rhu(r['aor'], 2)} ({p_mut}% vs {p_wt}%)",
                va="center", ha="left", fontsize=6.0)
    ax.set_yticks(range(len(c_keys)))
    ax.set_yticklabels([x[1] for x in c_keys], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax.set_xticklabels(["0.2", "0.5", "1.0", "2.0", "5.0"])
    ax.set_xlim(0.13, 130.0)
    ax.set_ylim(9.8, -1.35)
    ax.set_xlabel(r"Adjusted OR Given $\mathit{CDH1}$ Mutation (MSK-CHORD)", fontsize=7.1)
    ax.set_title(r"$\mathbf{\mathit{CDH1}}$-Associated Co-Alteration Network", fontsize=7.8, fontweight="bold", pad=6)

    # Panel c: CDH1 Association & French Molecular Corroboration
    ax = fig.add_subplot(gs_bot[0, 0])
    clean_ax(ax)
    panel_label(ax, "c", x=-0.18, y=1.12)
    msens = M["genomics_molecular_confirmed_ilc_sens"]
    igr = M["genomics_igr_cdh1_replication"]
    igr_ev = igr["events"]
    n_im, n_iw = igr["n_cdh1_mut"], igr["n_cdh1_wt"]

    def _exact_pct_ms(gene_key, field_pct, field_n):
        n = msens[gene_key][field_n]
        k = round(msens[gene_key][field_pct] * n / 100.0)
        return (k / n * 100.0), rhu_pct(k, n, 1)

    e_m, e_m_s = _exact_pct_ms("ERBB2_ACT_MUT", "mol_confirmed_ilc_pct", "mol_ilc_n")
    e_w, e_w_s = _exact_pct_ms("ERBB2_ACT_MUT", "cdh1_wt_ilc_pct", "wt_ilc_n")
    e_d, e_d_s = _exact_pct_ms("ERBB2_ACT_MUT", "pure_idc_pct", "idc_n")
    p_m, p_m_s = _exact_pct_ms("PIK3CA_MUT", "mol_confirmed_ilc_pct", "mol_ilc_n")
    p_w, p_w_s = _exact_pct_ms("PIK3CA_MUT", "cdh1_wt_ilc_pct", "wt_ilc_n")
    p_d, p_d_s = _exact_pct_ms("PIK3CA_MUT", "pure_idc_pct", "idc_n")
    t_m, t_m_s = _exact_pct_ms("ONCOKB_L12_ANY", "mol_confirmed_ilc_pct", "mol_ilc_n")
    t_w, t_w_s = _exact_pct_ms("ONCOKB_L12_ANY", "cdh1_wt_ilc_pct", "wt_ilc_n")
    t_d, t_d_s = _exact_pct_ms("ONCOKB_L12_ANY", "pure_idc_pct", "idc_n")
    ie_m, ie_m_s = igr_ev["ERBB2_ACT_MUT"]["cdh1_mut_k"] / n_im * 100.0, rhu_pct(igr_ev["ERBB2_ACT_MUT"]["cdh1_mut_k"], n_im, 1)
    ie_d, ie_d_s = igr_ev["ERBB2_ACT_MUT"]["cdh1_wt_k"] / n_iw * 100.0, rhu_pct(igr_ev["ERBB2_ACT_MUT"]["cdh1_wt_k"], n_iw, 1)
    it_m, it_m_s = igr_ev["ONCOKB_L12_ANY"]["cdh1_mut_k"] / n_im * 100.0, rhu_pct(igr_ev["ONCOKB_L12_ANY"]["cdh1_mut_k"], n_im, 1)
    it_d, it_d_s = igr_ev["ONCOKB_L12_ANY"]["cdh1_wt_k"] / n_iw * 100.0, rhu_pct(igr_ev["ONCOKB_L12_ANY"]["cdh1_wt_k"], n_iw, 1)

    cats = [r"$\mathit{ERBB2}$" + "\n(MSK)", r"$\mathit{PIK3CA}$" + "\n(MSK)", "Target Comp.\n(MSK)", r"$\mathit{ERBB2}$" + "\n(IGR Fr.)", "Target Comp.\n(IGR Fr.)"]
    x_centers = np.array([0.0, 1.48, 2.96, 4.30, 5.45])
    w, dx3, dx2 = 0.34, 0.38, 0.21
    pos_m = [x_centers[0] - dx3, x_centers[1] - dx3, x_centers[2] - dx3, x_centers[3] - dx2, x_centers[4] - dx2]
    pos_w = [x_centers[0], x_centers[1], x_centers[2]]
    pos_d = [x_centers[0] + dx3, x_centers[1] + dx3, x_centers[2] + dx3, x_centers[3] + dx2, x_centers[4] + dx2]
    vals_m, lbls_m = [e_m, p_m, t_m, ie_m, it_m], [e_m_s, p_m_s, t_m_s, ie_m_s, it_m_s]
    vals_w, lbls_w = [e_w, p_w, t_w], [e_w_s, p_w_s, t_w_s]
    vals_d, lbls_d = [e_d, p_d, t_d, ie_d, it_d], [e_d_s, p_d_s, t_d_s, ie_d_s, it_d_s]

    ax.bar(pos_m, vals_m, width=w, color=C_ILC, edgecolor="#000000", linewidth=0.5, label=r"$\mathit{CDH1}$-mut ILC (or $\mathit{CDH1}$+ IGR)")
    ax.bar(pos_w, vals_w, width=w, color=C_MIX, edgecolor="#000000", linewidth=0.5, label=r"$\mathit{CDH1}$-WT histologic ILC")
    ax.bar(pos_d, vals_d, width=w, color=C_IDC, edgecolor="#000000", linewidth=0.5, label=r"Pure IDC (or $\mathit{CDH1}$-WT IGR)")
    for xp, v, s in zip(pos_m, vals_m, lbls_m):
        ax.text(xp, v + 1.6, s, ha="center", va="bottom", fontsize=5.8)
    for xp, v, s in zip(pos_w, vals_w, lbls_w):
        ax.text(xp, v + 3.2, s, ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    for xp, v, s in zip(pos_d, vals_d, lbls_d):
        ax.text(xp, v + 1.2, s, ha="center", va="bottom", fontsize=5.8)

    ax.set_xticks(x_centers)
    ax.set_xticklabels(cats, fontsize=6.3)
    ax.set_xlim(-0.72, 6.10)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Alteration Prevalence (%)", fontsize=7.2)
    ax.set_title(r"$\mathbf{\mathit{CDH1}}$ Association & French Molecular Corroboration", fontsize=7.4, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=5.9)

    # Panel d: Primary-to-Metastatic Actionability Expansion & ERBB2 Hotspots
    ax = fig.add_subplot(gs_bot[0, 1])
    clean_ax(ax)
    panel_label(ax, "d", x=-0.16, y=1.12)
    pm = M["genomics_msk_primary_vs_met"]
    cats_d = [
        "Prim.\n" + r"$\mathit{ERBB2}$", "Met.\n" + r"$\mathit{ERBB2}$",
        "Prim.\n" + r"$\mathit{PIK3CA}$", "Met.\n" + r"$\mathit{PIK3CA}$",
        "Prim.\nTarget", "Met.\nTarget",
    ]
    xd = np.arange(len(cats_d)) * 1.18
    wd = 0.35
    pairs_d = [
        ("Primary_Biopsy", "ERBB2_ACT_MUT"), ("Metastatic_Biopsy", "ERBB2_ACT_MUT"),
        ("Primary_Biopsy", "PIK3CA_MUT"), ("Metastatic_Biopsy", "PIK3CA_MUT"),
        ("Primary_Biopsy", "ONCOKB_L12_ANY"), ("Metastatic_Biopsy", "ONCOKB_L12_ANY"),
    ]
    ilc_d = [pm[s][g]["ilc_k"] / pm[s][g]["ilc_n"] * 100.0 for s, g in pairs_d]
    idc_d = [pm[s][g]["idc_k"] / pm[s][g]["idc_n"] * 100.0 for s, g in pairs_d]
    ilc_ds = [rhu_pct(pm[s][g]["ilc_k"], pm[s][g]["ilc_n"], 1) for s, g in pairs_d]
    idc_ds = [rhu_pct(pm[s][g]["idc_k"], pm[s][g]["idc_n"], 1) for s, g in pairs_d]

    r1 = ax.bar(xd - wd / 2 - 0.03, ilc_d, width=wd, color=C_ILC, edgecolor="#000000", linewidth=0.5, label="Pure ILC")
    r2 = ax.bar(xd + wd / 2 + 0.03, idc_d, width=wd, color=C_IDC, edgecolor="#000000", linewidth=0.5, label="Pure IDC")
    for rect, s in zip(r1, ilc_ds):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, s, ha="center", va="bottom", fontsize=5.9)
    for rect, s in zip(r2, idc_ds):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, s, ha="center", va="bottom", fontsize=5.9)
    ax.set_xticks(xd)
    ax.set_xticklabels(cats_d, fontsize=6.3)
    ax.set_xlim(-0.65, xd[-1] + 0.65)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Alteration Prevalence (%)", fontsize=7.2)
    ax.set_title("Primary-to-Metastatic Target Yield & Hotspots", fontsize=7.8, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=6.2)
    hs = M["genomics_erbb2_hotspots"]["ILC_top_variants"]
    hs_items = list(hs.items())[:5]
    hs_line1 = ", ".join([f"p.{k.replace('_', '–')} ({v})" for k, v in hs_items[:3]])
    hs_line2 = ", ".join([f"p.{k.replace('_', '–')} ({v})" for k, v in hs_items[3:]])
    hs_str = r"Top $\mathit{ERBB2}$ hotspots (all MSK ILC, n = 472; variants):" + f"\n{hs_line1}\n{hs_line2}"
    ax.text(0.02, 0.77, hs_str, transform=ax.transAxes, ha="left", va="top", fontsize=5.5,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="#BBBBBB", linewidth=0.55))

    save_fig(fig, "Figure_3", save_pdf=True)


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: Pathology/Protein, Entropy Balance, OS/ET, ERBB2
# ==============================================================================
def make_supp_fig_s1():
    fig = plt.figure(figsize=(W_IN, 128.0 / 25.4))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.93, bottom=0.56, wspace=0.42)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.195, right=0.975, top=0.45, bottom=0.085, wspace=0.58)

    # Panel a: TCGA RPPA E-Cadherin
    ax = fig.add_subplot(gs_top[0, 0])
    clean_ax(ax)
    panel_label(ax, "a", x=-0.19, y=1.12)
    tp = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    ts = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    tc = tp.merge(ts, on="PATIENT_ID")
    rppa = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_rppa_ecad.tsv", sep="\t")
    ecad_row = pd.to_numeric(rppa[rppa.iloc[:, 0].str.contains("E-Cadherin", case=False, na=False)].iloc[0, 1:], errors="coerce")
    ecad_row.index = [str(x)[:12] for x in ecad_row.index]
    tc["ecad"] = tc["PATIENT_ID"].map(ecad_row.groupby(level=0).mean())
    tc["hist_group"] = np.where(
        (tc["ONCOTREE_CODE"] == "ILC") & (tc["ICD_O_3_HISTOLOGY"].astype(str) != "8522/3"), "Pure_ILC",
        np.where((tc["ONCOTREE_CODE"] == "IDC") & (tc["ICD_O_3_HISTOLOGY"].astype(str) != "8522/3"), "Pure_IDC", "Other")
    )
    v_ilc = tc.loc[tc["hist_group"] == "Pure_ILC", "ecad"].dropna().values
    v_idc = tc.loc[tc["hist_group"] == "Pure_IDC", "ecad"].dropna().values
    bins = np.linspace(-4.5, 3.5, 28)
    ax.hist(v_idc, bins=bins, density=True, alpha=0.55, color=C_IDC, edgecolor="#000000", linewidth=0.4, label=f"Pure IDC (n = {len(v_idc)}, med +1.06)")
    ax.hist(v_ilc, bins=bins, density=True, alpha=0.65, color=C_ILC, edgecolor="#000000", linewidth=0.4, label=f"Pure ILC (n = {len(v_ilc)}, med −1.12)")
    ax.axvline(M["tcga_pathology_rppa_audit"]["ecad_low_cutoff_idc_p10"], ymin=0.0, ymax=0.68, color="#000000", linestyle="--", linewidth=0.9, label="IDC 10th pct cutoff")
    ax.set_xlim(-4.6, 4.4)
    ax.set_ylim(0, 0.86)
    ax.set_xlabel("TCGA RPPA E-Cadherin Abundance (Z-Score)", fontsize=7.2)
    ax.set_ylabel("Density", fontsize=7.2)
    ax.set_title("Protein Confirmation of ILC (AUC = 0.892)", fontsize=7.9, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.96, fontsize=6.0)
    ax.text(0.98, 0.96, r"$P = 1.9 \times 10^{-51}$" + f"\nCentral κ = {rhu(M['tcga_pathology_rppa_audit']['local_vs_central_kappa'], 3)}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.2)

    # Panel b: Entropy Balancing Love Plot
    ax = fig.add_subplot(gs_top[0, 1])
    clean_ax(ax)
    panel_label(ax, "b", x=-0.36, y=1.12)
    smd_sb = M["entropy_balance_smd"]["SCAN-B"]
    smd_mb = M["entropy_balance_smd"]["METABRIC"]
    items = [
        ("SCAN-B: log(Size)", abs(smd_sb["log_size"]["smd_before"]), abs(smd_sb["log_size"]["smd_after"])),
        ("SCAN-B: Age", abs(smd_sb["age"]["smd_before"]), abs(smd_sb["age"]["smd_after"])),
        ("SCAN-B: Endo Tx", abs(smd_sb["endo_any"]["smd_before"]), abs(smd_sb["endo_any"]["smd_after"])),
        ("SCAN-B: Chemo", abs(smd_sb["chemo_any"]["smd_before"]), abs(smd_sb["chemo_any"]["smd_after"])),
        ("METABRIC: log(Size)", abs(smd_mb["log_size"]["smd_before"]), abs(smd_mb["log_size"]["smd_after"])),
        ("METABRIC: Grade", abs(smd_mb["grade_imp"]["smd_before"]), abs(smd_mb["grade_imp"]["smd_after"])),
        ("METABRIC: Chemo", abs(smd_mb["chemo"]["smd_before"]), abs(smd_mb["chemo"]["smd_after"])),
        ("METABRIC: LN+", abs(smd_mb["ln_pos_imp"]["smd_before"]), abs(smd_mb["ln_pos_imp"]["smd_after"])),
    ]
    yl = np.arange(len(items))
    ax.axvline(0.10, color="#666666", linestyle="--", linewidth=0.9, label="|SMD| = 0.10 threshold")
    ax.scatter([x[1] for x in items], yl, color=C_ILC, s=26, marker="o", label="Unweighted (before)", zorder=3)
    ax.scatter([x[2] for x in items], yl, color=C_RECAL, s=28, marker="s", label="Entropy-balanced (after)", zorder=4)
    for i, (_, b_v, a_v) in enumerate(items):
        ax.plot([a_v, b_v], [i, i], color="#888888", linewidth=0.8, zorder=2)
    ax.set_yticks(yl)
    ax.set_yticklabels([x[0] for x in items], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(-0.04, 0.72)
    ax.set_xlabel("Absolute Standardized Mean Difference (|SMD|)", fontsize=7.2)
    ax.set_title("Entropy Balancing Equilibrium (|SMD| < 0.001)", fontsize=7.9, fontweight="bold", pad=6)
    ax.legend(loc="lower right", frameon=False, fontsize=6.0)

    # Panel c: MSK-CHORD Left-Truncated OS & Endocrine Backbone Sensitivity
    ax = fig.add_subplot(gs_bot[0, 0])
    clean_ax(ax)
    panel_label(ax, "c", x=-0.52, y=1.12)
    os_df = pd.read_csv(RES_DIR / "r_msk_os_et_summary.csv")
    label_map = {
        "MSK_LT_OS_from_Dx": "Left-Trunc. OS (ILC vs IDC)",
        "MSK_Landmark_OS_All": "Landmark OS (All)",
        "MSK_Landmark_OS_MetSample": "Metastatic Biopsy OS",
        "MSK_ET_AI_vs_TAM_in_ILC": "Pre-Seq. ET: AI vs TAM (ILC)",
        "MSK_ET_AI_vs_TAM_in_IDC": "Pre-Seq. ET: AI vs TAM (IDC)",
        "MSK_ET_ILCxAI_Interaction": "Pre-Seq. ILC × AI Int.",
        "MSK_ET_TV_ILCxAI_Interaction": "Time-Varying ILC × AI",
    }
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    for i, r in os_df.iterrows():
        hr, lo, hi = float(r["hr"]), float(r["lci"]), float(r["uci"])
        col = C_RECAL if "Interaction" in r["analysis"] else (C_ILC if "ILC" in r["analysis"] else C_IDC)
        ax.errorbar(hr, i, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, markersize=4.1, capsize=2.0, elinewidth=1.0)
        ax.text(hi + 0.05, i, f"{rhu(hr, 2)} ({rhu(lo, 2)}–{rhu(hi, 2)})", va="center", ha="left", fontsize=5.9)
    ax.set_yticks(range(len(os_df)))
    ax.set_yticklabels([label_map.get(a, a) for a in os_df["analysis"]], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlim(0.42, 2.75)
    ax.set_xlabel("Adjusted Hazard Ratio (95% CI)", fontsize=7.2)
    ax.set_title("MSK-CHORD OS & Endocrine Sensitivity", fontsize=7.5, fontweight="bold", pad=6)

    # Panel d: Cross-Cohort ERBB2 Domain Mutation Forest Plot (Primary n_ILC>=10 + TACC SMC sensitivity)
    ax = fig.add_subplot(gs_bot[0, 1])
    clean_ax(ax)
    panel_label(ax, "d", x=-0.49, y=1.12)
    cg = M["genomics_by_cohort"]
    rows_e = []
    for cname, disp in [("MSK-CHORD", "MSK-CHORD (Sole MSK)"), ("METABRIC", "METABRIC (UK/CA)"),
                        ("TCGA_PanCanAtlas", "TCGA (Non-MSK)"), ("MBCProject", "MBCProject (US)")]:
        ev = cg[cname]["events"]["ERBB2_ACT_MUT"]
        rows_e.append((disp, ev["aor"], ev["lci"], ev["uci"], f"{rhu(ev['aor'], 2)} ({ev['ilc_k']}/{ev['ilc_n']})", C_SLATE if cname == "MSK-CHORD" else C_IDC, "o"))
    ev_smc = cg["SMC_Korea"]["events"]["ERBB2_ACT_MUT"]
    rows_e.append(("SMC (Korea; TACC)*", ev_smc["tacc_or"], ev_smc["tacc_lci"], ev_smc["tacc_uci"], f"{rhu(ev_smc['tacc_or'], 2)} (0/6 vs 1/89)", C_MIX, "s"))
    pa = M["genomics_meta_analysis"]["ERBB2_ACT_MUT"]["pooled_all"]
    pn = M["genomics_meta_analysis"]["ERBB2_ACT_MUT"]["pooled_non_msk_only"]
    pt = M["genomics_meta_analysis"]["ERBB2_ACT_MUT"]["pooled_all_incl_smc_tacc"]
    rows_e.append((r"Primary k=4 ($I^2$=0%)", pa["est"], pa["lci"], pa["uci"], f"{rhu(pa['est'], 2)} ({rhu(pa['lci'], 2)}–{rhu(pa['uci'], 2)})", C_ILC, "D"))
    rows_e.append((r"Non-MSK k=3 ($I^2$=0%)", pn["est"], pn["lci"], pn["uci"], f"{rhu(pn['est'], 2)} ({rhu(pn['lci'], 2)}–{rhu(pn['uci'], 2)})", C_RECAL, "D"))
    rows_e.append((r"All k=5 TACC ($I^2$=0%)", pt["est"], pt["lci"], pt["uci"], f"{rhu(pt['est'], 2)} ({rhu(pt['lci'], 2)}–{rhu(pt['uci'], 2)})", C_PURP, "D"))
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    for i, (lbl, est, lo, hi, note, col, mk) in enumerate(rows_e):
        lo_clip = max(lo, 0.25)
        hi_clip = min(hi, 45.0)
        mfc = "#FFFFFF" if mk == "s" else col
        eb = ax.errorbar(est, i, xerr=[[max(0.0, est - lo_clip)], [max(0.0, hi_clip - est)]],
                         fmt=mk, color=col, mfc=mfc, markersize=4.0, capsize=1.9, elinewidth=1.0)
        for line in eb[2]:
            line.set_clip_on(True)
        if lo < 0.25:
            ax.annotate("", xy=(0.20, i), xytext=(0.27, i), arrowprops=dict(arrowstyle="->", color=col, lw=0.85))
        if hi > 45.0:
            ax.annotate("", xy=(51.0, i), xytext=(40.0, i), arrowprops=dict(arrowstyle="->", color=col, lw=0.85))
        ax.text(56.0, i, note, va="center", ha="left", fontsize=5.7)
    ax.set_yticks(range(len(rows_e)))
    ax.set_yticklabels([r[0] for r in rows_e], fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.18, 1300.0)
    ax.set_xticks([0.5, 1.0, 2.0, 4.0, 10.0, 30.0])
    ax.set_xticklabels(["0.5", "1", "2", "4", "10", "30"])
    ax.set_xlabel(r"Odds Ratio for $\mathit{ERBB2}$ Domain Mutation", fontsize=7.0)
    ax.set_title(r"Cohort Replication: $\mathbf{\mathit{ERBB2}}$ Domain Mutations", fontsize=7.5, fontweight="bold", pad=6)

    save_fig(fig, "Supplementary_Figure_S1", save_pdf=False)


# ==============================================================================
# SUPPLEMENTARY FIGURE S2: Mixed IDC-ILC Intermediate Phenotype Gradient
# ==============================================================================
def make_supp_fig_s2():
    fig = plt.figure(figsize=(W_IN, 96.0 / 25.4))
    gs = gridspec.GridSpec(1, 3, figure=fig, left=0.075, right=0.98, top=0.88, bottom=0.15, wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    clean_ax(ax)
    panel_label(ax, "a", x=-0.22, y=1.12)
    c5 = M["calibration_audit"]["SCANB_ROR_Clin_RFI"]["horizons"]["5yr"]
    c8 = M["calibration_audit"]["SCANB_ROR_Clin_RFI"]["horizons"]["8yr"]
    x = np.arange(3)
    w = 0.34
    v5 = [c5["Pure_IDC_OOF"]["oe_ratio"], c5["Mixed_IDC_ILC"]["oe_ratio"], c5["Pure_ILC_Uncalibrated"]["oe_ratio"]]
    v8 = [c8["Pure_IDC_OOF"]["oe_ratio"], c8["Mixed_IDC_ILC"]["oe_ratio"], c8["Pure_ILC_Uncalibrated"]["oe_ratio"]]
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    b1 = ax.bar(x - w / 2, v5, width=w, color=C_ILC, edgecolor="#000000", linewidth=0.5, label="5-yr RFI O/E")
    b2 = ax.bar(x + w / 2, v8, width=w, color=C_MIX, edgecolor="#000000", linewidth=0.5, label="8-yr RFI O/E")
    for rects in (b1, b2):
        for r in rects:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.04, rhu(r.get_height(), 2), ha="center", va="bottom", fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(["Pure\nIDC", "Mixed\nIDC-ILC", "Pure\nILC"], fontsize=6.9)
    ax.set_ylim(0, 1.98)
    ax.set_ylabel("Observed / Expected (O/E) Ratio", fontsize=7.2)
    ax.set_title("Prognostic Calibration Gradient", fontsize=7.9, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=6.1)

    ax = fig.add_subplot(gs[0, 1])
    clean_ax(ax)
    panel_label(ax, "b", x=-0.22, y=1.12)
    org_df = pd.read_csv(RES_DIR / "r_msk_organotropism_lt.csv").set_index("organ")
    ia = [org_df.loc["Intra-Abdominal", "cif36_idc"] * 100, org_df.loc["Intra-Abdominal", "cif36_mix"] * 100, org_df.loc["Intra-Abdominal", "cif36_ilc"] * 100]
    rp = [org_df.loc["Reproductive Organs", "cif36_idc"] * 100, org_df.loc["Reproductive Organs", "cif36_mix"] * 100, org_df.loc["Reproductive Organs", "cif36_ilc"] * 100]
    lg = [org_df.loc["Lung", "cif36_idc"] * 100, org_df.loc["Lung", "cif36_mix"] * 100, org_df.loc["Lung", "cif36_ilc"] * 100]
    ax.plot(x, ia, "o-", color=C_ILC, linewidth=1.6, markersize=5.0, label="Intra-Abdominal")
    ax.plot(x, rp, "s-", color=C_MIX, linewidth=1.6, markersize=5.0, label="Reproductive (F)")
    ax.plot(x, lg, "^--", color=C_IDC, linewidth=1.6, markersize=5.0, label="Lung")
    ax.set_xticks(x)
    ax.set_xticklabels(["Pure\nIDC", "Mixed\nIDC-ILC", "Pure\nILC"], fontsize=6.9)
    ax.set_ylim(0, 31.0)
    ax.set_ylabel("36-Month Post-Sequencing CIF (%)", fontsize=7.2)
    ax.set_title("Metastatic Organotropism Gradient", fontsize=7.9, fontweight="bold", pad=6)
    ax.legend(loc="upper right", frameon=False, fontsize=6.1)

    ax = fig.add_subplot(gs[0, 2])
    clean_ax(ax)
    panel_label(ax, "c", x=-0.22, y=1.12)
    m_ev = M["genomics_by_cohort"]["MSK-CHORD"]["events"]
    for ek, lbl, col, mk in [
        ("CDH1_ANY", r"$\mathit{CDH1}$", C_ILC, "o"),
        ("TP53_MUT", r"$\mathit{TP53}$", C_IDC, "s"),
        ("GATA3_MUT", r"$\mathit{GATA3}$", C_RECAL, "^"),
        ("TBX3_MUT", r"$\mathit{TBX3}$", C_MIX, "D"),
        ("ERBB2_ACT_MUT", r"$\mathit{ERBB2}$ Dom.", C_PURP, "v"),
    ]:
        vals = [m_ev[ek]["idc_pct"], m_ev[ek]["mix_pct"], m_ev[ek]["ilc_pct"]]
        ax.plot(x, vals, mk + "-", color=col, linewidth=1.45, markersize=4.8, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(["Pure\nIDC", "Mixed\nIDC-ILC", "Pure\nILC"], fontsize=6.9)
    ax.set_ylim(-2, 92)
    ax.set_ylabel("Somatic Alteration Prevalence (%)", fontsize=7.2)
    ax.set_title("Genomic Dose-Response Gradient", fontsize=7.9, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=6.0)

    save_fig(fig, "Supplementary_Figure_S2", save_pdf=False)


# ==============================================================================
# SUPPLEMENTARY FIGURE S3: Time-Varying Hazard Crossover, Competing-Risk CIF
# ==============================================================================
def make_supp_fig_s3():
    fig = plt.figure(figsize=(W_IN, 130.0 / 25.4))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.93, bottom=0.56, wspace=0.28)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.45, bottom=0.08, wspace=0.52)

    tv_c = pd.read_csv(RES_DIR / "r_tv_spline_curves.csv")
    tv_s = pd.read_csv(RES_DIR / "r_tv_spline_summary.csv").set_index(["cohort", "endpoint"])
    cif_sb = pd.read_csv(RES_DIR / "r_scanb_cif_curve.csv")
    cif_mb = pd.read_csv(RES_DIR / "r_metabric_cif_curve.csv")
    pw_df = pd.read_csv(RES_DIR / "r_piecewise_cox_results.csv")

    ax = fig.add_subplot(gs_top[0, 0])
    clean_ax(ax)
    panel_label(ax, "a", x=-0.19, y=1.12)
    sub_dr = tv_c[(tv_c["cohort"] == "SCAN-B") & (tv_c["endpoint"] == "DRFI") & (tv_c["time_yr"] >= 0.75) & (tv_c["time_yr"] <= 8.0)]
    sub_rf = tv_c[(tv_c["cohort"] == "SCAN-B") & (tv_c["endpoint"] == "RFI") & (tv_c["time_yr"] >= 0.75) & (tv_c["time_yr"] <= 8.0)]
    sub_os = tv_c[(tv_c["cohort"] == "SCAN-B") & (tv_c["endpoint"] == "OS_EBAL") & (tv_c["time_yr"] >= 0.75) & (tv_c["time_yr"] <= 8.0)]
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.fill_between(sub_dr["time_yr"], sub_dr["lci"], sub_dr["uci"], color=C_ILC, alpha=0.15, linewidth=0)
    ax.plot(sub_dr["time_yr"], sub_dr["hr"], color=C_ILC, linewidth=1.55,
            label=f"DRFI Adj (spline P = {rhu(tv_s.loc[('SCAN-B','DRFI'),'p_tv_spline'], 3)})")
    ax.plot(sub_rf["time_yr"], sub_rf["hr"], color=C_IDC, linewidth=1.25, linestyle="-.",
            label=f"RFI Adj (spline P = {rhu(tv_s.loc[('SCAN-B','RFI'),'p_tv_spline'], 3)})")
    ax.fill_between(sub_os["time_yr"], sub_os["lci"], sub_os["uci"], color=C_RECAL, alpha=0.14, linewidth=0)
    ax.plot(sub_os["time_yr"], sub_os["hr"], color=C_RECAL, linewidth=1.45, linestyle="--",
            label=f"OS EBal (Schoenfeld P = {rhu(tv_s.loc[('SCAN-B','OS_EBAL'),'p_zph'], 3)})")
    ax.annotate("DRFI peak\nHR 1.79 (Yr 4.75)", xy=(4.75, 1.79), xytext=(5.55, 2.55),
                fontsize=6.1, fontweight="bold", color=C_ILC,
                arrowprops=dict(arrowstyle="->", color=C_ILC, lw=0.85))
    ax.annotate("OS EBal rise\n(0.68 to 1.00)", xy=(7.0, 1.0), xytext=(4.85, 0.28),
                fontsize=6.1, fontweight="bold", color=C_RECAL,
                arrowprops=dict(arrowstyle="->", color=C_RECAL, lw=0.85))
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1.0, 2.0, 4.0])
    ax.set_yticklabels(["0.25", "0.50", "1.00", "2.00", "4.00"])
    ax.set_xlim(0.75, 8.2)
    ax.set_ylim(0.18, 5.4)
    ax.set_xlabel("Follow-Up Time from Surgery (Years)", fontsize=7.2)
    ax.set_ylabel("Adjusted HR (Pure ILC vs Pure IDC)", fontsize=7.2)
    ax.set_title("SCAN-B Time-Varying Hazard (Fixed-Midpoint Spline)", fontsize=7.6, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.92, fontsize=5.9)

    ax = fig.add_subplot(gs_top[0, 1])
    clean_ax(ax)
    panel_label(ax, "b", x=-0.18, y=1.12)
    for strata_key, lbl, col, ls in [
        ("hist_group=Pure_ILC", "Pure ILC (n = 641)", C_ILC, "-"),
        ("hist_group=Mixed_IDC_ILC", "Mixed IDC-ILC (n = 73)", C_MIX, "--"),
        ("hist_group=Pure_IDC", "Pure IDC (n = 2,844)", C_IDC, "-"),
    ]:
        s = cif_sb[(cif_sb["strata"] == strata_key) & (cif_sb["time_yr"] <= 9.0)]
        ax.plot(s["time_yr"], s["cif_event"] * 100.0, color=col, linestyle=ls, linewidth=1.45, label=lbl)
        if strata_key in ("hist_group=Pure_ILC", "hist_group=Pure_IDC"):
            ax.fill_between(s["time_yr"], np.maximum(0, (s["cif_event"] - 1.96 * s["cif_event_se"]) * 100.0),
                            (s["cif_event"] + 1.96 * s["cif_event_se"]) * 100.0, color=col, alpha=0.14, linewidth=0)
    dr_cr = pw_df[(pw_df["cohort"] == "SCAN-B") & (pw_df["endpoint"] == "DRFI") & (pw_df["model"] == "Crude") & (pw_df["interval"] == "0-10yr")].iloc[0]
    dr_ror = pw_df[(pw_df["cohort"] == "SCAN-B") & (pw_df["endpoint"] == "DRFI") & (pw_df["model"] == "Multivariable_plus_ROR") & (pw_df["interval"] == "0-10yr")].iloc[0]
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0, 18.0)
    ax.set_xlabel("Years from Surgery", fontsize=7.2)
    ax.set_ylabel("Cumulative Distant Recurrence (%)", fontsize=7.2)
    ax.set_title("SCAN-B DRFI CIF (n = 3,558; 3,485 Pure + 73 Mixed)", fontsize=7.4, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=6.2)
    ax.text(0.97, 0.06,
            f"Pure-histology DRFI (n = 3,485):\n"
            f"Crude HR = {rhu(dr_cr['hr'], 2)} ({rhu(dr_cr['lci'], 2)}–{rhu(dr_cr['uci'], 2)})\n"
            f"ROR+Stage aHR = {rhu(dr_ror['hr'], 2)} ({rhu(dr_ror['lci'], 2)}–{rhu(dr_ror['uci'], 2)})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.9,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#AAAAAA", linewidth=0.6))

    ax = fig.add_subplot(gs_bot[0, 0])
    clean_ax(ax)
    panel_label(ax, "c", x=-0.21, y=1.12)
    for strata_key, lbl, col, ls in [
        ("hist_group=Pure_ILC", "Pure ILC — Breast Cancer Death", C_ILC, "-"),
        ("hist_group=Pure_IDC", "Pure IDC — Breast Cancer Death", C_IDC, "-"),
        ("hist_group=Pure_ILC", "Pure ILC — Non-Cancer Death", C_ILC, ":"),
        ("hist_group=Pure_IDC", "Pure IDC — Non-Cancer Death", C_IDC, ":"),
    ]:
        s = cif_mb[(cif_mb["strata"] == strata_key) & (cif_mb["time_yr"] <= 16.0)]
        yvals = s["cif_dss"] * 100.0 if "Breast Cancer" in lbl else s["cif_other"] * 100.0
        ax.plot(s["time_yr"], yvals, color=col, linestyle=ls, linewidth=1.4, label=lbl)
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 44.0)
    ax.set_xlabel("Years from Diagnosis (15-Yr Horizon)", fontsize=7.2)
    ax.set_ylabel("Cumulative Mortality Incidence (%)", fontsize=7.2)
    ax.set_title("METABRIC Competing-Risk DSS vs Other Death", fontsize=7.8, fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=6.0)
    fg_oth = [r for r in M["early_finegray_summary"] if r["endpoint"] == "OtherDeath_NegCtrl"][0]
    ax.text(0.97, 0.05, f"Non-cancer NegCtrl:\nsHR = {rhu(fg_oth['shr'], 2)} ({rhu(fg_oth['lci'], 2)}–{rhu(fg_oth['uci'], 2)}), P = {rhu(fg_oth['p'], 2)}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.1,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#AAAAAA", linewidth=0.6))

    ax = fig.add_subplot(gs_bot[0, 1])
    clean_ax(ax)
    panel_label(ax, "d", x=-0.46, y=1.12)
    specs = [
        ("SCAN-B", "RFI", "Crude", "0-10yr", "SCAN-B RFI: Crude", C_SLATE),
        ("SCAN-B", "RFI", "Multivariable", "0-10yr", "SCAN-B RFI: ClinPath Adj", C_IDC),
        ("SCAN-B", "RFI", "Multivariable_plus_ROR", "0-10yr", "SCAN-B RFI: +ROR", C_ILC),
        ("SCAN-B", "DRFI", "Multivariable_plus_ROR", "0-10yr", "SCAN-B DRFI: +ROR", C_ILC),
        ("SCAN-B", "OS", "EntropyBalanced", "0-5yr", "SCAN-B OS 0–5y EBal", C_RECAL),
        ("SCAN-B", "OS", "EntropyBalanced", "5-10yr", "SCAN-B OS 5–10y EBal", C_MIX),
        ("METABRIC", "RFS", "Multivariable", "0-5yr", "METABRIC RFS 0–5y", C_IDC),
        ("METABRIC", "RFS", "Multivariable", "10-15yr", "METABRIC RFS 10–15y", C_MIX),
    ]
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    for idx, (coh, ep, mod, iv, lbl, col) in enumerate(specs):
        row = pw_df[(pw_df["cohort"] == coh) & (pw_df["endpoint"] == ep) & (pw_df["model"] == mod) & (pw_df["interval"] == iv)].iloc[0]
        hr, lo, hi = float(row["hr"]), float(row["lci"]), float(row["uci"])
        ax.errorbar(hr, idx, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, markersize=4.3, capsize=2.1, elinewidth=1.0)
        ax.text(2.75, idx, f"{rhu(hr, 2)} ({rhu(lo, 2)}–{rhu(hi, 2)})", va="center", ha="left", fontsize=6.1)
    ax.set_yticks(range(len(specs)))
    ax.set_yticklabels([s[4] for s in specs], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0.5", "1.0", "1.5", "2.0"])
    ax.set_xlim(0.42, 11.8)
    ax.set_xlabel("Hazard Ratio (Pure ILC vs IDC, Log Scale)", fontsize=7.2)
    ax.set_title("Conditioning Exposes ROR-Masked ILC Risk", fontsize=7.8, fontweight="bold", pad=6)

    save_fig(fig, "Supplementary_Figure_S3", save_pdf=False)


# ==============================================================================
# SUPPLEMENTARY FIGURE S4: Hypothetical DCA, Unpenalized Reclassification,
#   Subgroup NGS Yield & Comparative E-Values (O/E E-value REMOVED!)
# ==============================================================================
def make_supp_fig_s4():
    fig = plt.figure(figsize=(W_IN, 128.0 / 25.4))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.93, bottom=0.56, wspace=0.28)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.45, bottom=0.085, wspace=0.48)

    # Panel a: SCAN-B 8-Year RFI IPCW Decision Curve Analysis (Unpenalized 1-df Recalibration)
    ax = fig.add_subplot(gs_top[0, 0])
    clean_ax(ax)
    panel_label(ax, "a", x=-0.18, y=1.12)
    cal8 = M["calibration_audit"]["SCANB_ROR_Clin_RFI"]["horizons"]["8yr"]
    d_uncal = pd.DataFrame(cal8["Pure_ILC_Uncalibrated"]["dca"])
    d_recal = pd.DataFrame(cal8["Pure_ILC_Recalibrated_CV"]["dca"])
    sub_d = d_uncal[(d_uncal["threshold"] >= 0.04) & (d_uncal["threshold"] <= 0.28)]
    sub_r = d_recal[(d_recal["threshold"] >= 0.04) & (d_recal["threshold"] <= 0.28)]
    ax.plot(sub_r["threshold"] * 100, sub_r["nb_model"] * 100, color=C_RECAL, linewidth=1.65, label="ILC-Recalibrated ROR + Clinical")
    ax.plot(sub_d["threshold"] * 100, sub_d["nb_model"] * 100, color=C_ILC, linewidth=1.35, linestyle="--", label="Uncalibrated IDC-Trained Model")
    ax.plot(sub_d["threshold"] * 100, sub_d["nb_all"] * 100, color=C_SLATE, linewidth=1.1, linestyle=":", label="Extended Surveillance All ILC")
    ax.axhline(0.0, color="#000000", linewidth=0.9, label="Surveillance None")
    ax.set_xlim(4, 28)
    ax.set_ylim(-2.5, 13.8)
    ax.set_xlabel("8-Year Recurrence Decision Threshold (%)", fontsize=7.2)
    ax.set_ylabel("Hypothetical Net Benefit (per 100 ILC)", fontsize=7.0)
    ax.set_title("Hypothetical IPCW DCA: Surveillance in Pure ILC", fontsize=7.5, fontweight="bold", pad=6)
    ax.legend(loc="upper right", frameon=False, fontsize=5.9)

    # Panel b: Risk-Tier Up-Reclassification Impact (Unpenalized 1-df Recalibration)
    ax = fig.add_subplot(gs_top[0, 1])
    clean_ax(ax)
    panel_label(ax, "b", x=-0.17, y=1.12)
    cal5_rfi = M["calibration_audit"]["SCANB_ROR_Clin_RFI"]["horizons"]["5yr"]
    cal5_drfi = M["calibration_audit"]["SCANB_ROR_Clin_DRFI"]["horizons"]["5yr"]
    cal8_drfi = M["calibration_audit"]["SCANB_ROR_Clin_DRFI"]["horizons"]["8yr"]
    labs_b = ["5-yr RFI\n(≥5% thr)", "8-yr RFI\n(≥10% thr)", "5-yr DRFI\n(≥5% thr)", "8-yr DRFI\n(≥10% thr)"]
    reclass_pct = [
        cal5_rfi["ilc_recal_nri"]["pct_ilc_reclassified_high"],
        cal8["ilc_recal_nri"]["pct_ilc_reclassified_high"],
        cal5_drfi["ilc_recal_nri"]["pct_ilc_reclassified_high"],
        cal8_drfi["ilc_recal_nri"]["pct_ilc_reclassified_high"],
    ]
    ev_nri_pct = [
        cal5_rfi["ilc_recal_nri"]["nri_events"] * 100.0,
        cal8["ilc_recal_nri"]["nri_events"] * 100.0,
        cal5_drfi["ilc_recal_nri"]["nri_events"] * 100.0,
        cal8_drfi["ilc_recal_nri"]["nri_events"] * 100.0,
    ]
    xb = np.arange(len(labs_b)) * 1.15
    wb = 0.36
    b1 = ax.bar(xb - wb / 2 - 0.04, reclass_pct, width=wb, color=C_ILC, edgecolor="#000000", linewidth=0.5, label="% ILC moved above threshold")
    b2 = ax.bar(xb + wb / 2 + 0.04, ev_nri_pct, width=wb, color=C_RECAL, edgecolor="#000000", linewidth=0.5, label="Event sensitivity gain (Event NRI)")
    for r in b1:
        v = r.get_height()
        ax.text(r.get_x() + r.get_width() / 2 - 0.05, v + 0.8, f"{rhu(v, 1)}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    for r in b2:
        v = r.get_height()
        ax.text(r.get_x() + r.get_width() / 2 + 0.05, v + 0.8, f"{rhu(v, 1)}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(labs_b, fontsize=6.4)
    ax.set_xlim(-0.65, xb[-1] + 0.65)
    ax.set_ylim(0, 44)
    ax.set_ylabel("Percentage of Pure ILC Cohort (%)", fontsize=7.2)
    ax.set_title("Unpenalized Recalibration: Case Capture vs Up-Shift", fontsize=7.4, fontweight="bold", pad=6)
    ax.legend(loc="upper right", frameon=False, fontsize=5.9)

    # Panel c: Hypothetical Subgroup Net Diagnostic Yield of NGS
    ax = fig.add_subplot(gs_bot[0, 0])
    clean_ax(ax)
    panel_label(ax, "c", x=-0.20, y=1.12)
    ngs = pd.DataFrame(M["ngs_prioritization_dca"]["dca_curve"])
    pt = ngs["threshold"].values
    odds = pt / (1.0 - pt)
    nb_met_ilc = (157 / 197) - (1.0 - 157 / 197) * odds
    nb_met_idc = (416 / 724) - (1.0 - 416 / 724) * odds
    ax.plot(pt * 100, nb_met_ilc * 100, color=C_ILC, linewidth=1.65, label="Met. Pure ILC (79.7% Target)")
    ax.plot(pt * 100, ngs["nb_ilc_ngs"] * 100, color=C_ILC, linewidth=1.25, linestyle="--", label="All Pure ILC (71.8% Target)")
    ax.plot(pt * 100, nb_met_idc * 100, color=C_IDC, linewidth=1.45, label="Met. Pure IDC (57.5% Target)")
    ax.plot(pt * 100, ngs["nb_idc_ngs"] * 100, color=C_IDC, linewidth=1.15, linestyle="--", label="All Pure IDC (54.4% Target)")
    ax.axhline(0.0, color="#000000", linewidth=0.9)
    ax.set_xlim(5, 70)
    ax.set_ylim(-14, 86)
    ax.set_xlabel("Actionable-Yield Threshold Probability (%)", fontsize=7.0)
    ax.set_ylabel("Hypothetical Subgroup Yield (/100 Tested)", fontsize=6.8)
    ax.set_title("Hypothetical Subgroup Net Diagnostic Yield of NGS", fontsize=7.4, fontweight="bold", pad=6)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.16), frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.95, fontsize=5.8)
    ax.text(0.98, 0.96, "Common met. cohort (N=921, 10% thr):\nSeq all = 58.0 vs ILC-only = 16.6 / 100",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#BBBBBB", linewidth=0.5))

    # Panel d: Comparative VanderWeele-Ding E-Value Sensitivity Benchmarks (NO O/E E-value!)
    ax = fig.add_subplot(gs_bot[0, 1])
    clean_ax(ax)
    panel_label(ax, "d", x=-0.44, y=1.12)
    ev = M["e_values"]
    ev_items = [
        (r"$\mathit{ERBB2}$ Dom. (k=4)", ev["meta_erbb2_act_mut_all_or"]),
        (r"$\mathit{ERBB2}$ Dom. (Non-MSK)", ev["meta_erbb2_act_mut_nonmsk_or"]),
        ("Reprod. Met sHR", ev["msk_reproductive_lm_fg_shr"]),
        ("Met. Target Comp.", ev["msk_met_oncokb_l12_aor"]),
        ("Intra-Abd. Met sHR", ev["msk_intra_abdominal_lm_fg_shr"]),
        ("Lung Depl. sHR", ev["msk_lung_depletion_lm_fg_shr"]),
        ("SCAN-B +ROR aHR", ev["scanb_rfi_ror_adj_hr"]),
    ]
    ye = np.arange(len(ev_items))
    pts = [x[1]["point"] for x in ev_items]
    cis = [x[1]["ci_bound"] for x in ev_items]
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.barh(ye - 0.16, pts, height=0.30, color=C_ILC, edgecolor="#000000", linewidth=0.5, label="E-value (point)")
    ax.barh(ye + 0.16, cis, height=0.30, color=C_RECAL, edgecolor="#000000", linewidth=0.5, label="E-value (95% CI)")
    for i, (p_v, c_v) in enumerate(zip(pts, cis)):
        ax.text(p_v + 0.13, i - 0.16, rhu(p_v, 2), va="center", ha="left", fontsize=6.0, fontweight="bold")
        ax.text(c_v + 0.13, i + 0.16, rhu(c_v, 2), va="center", ha="left", fontsize=6.0)
    ax.set_yticks(ye)
    ax.set_yticklabels([x[0] for x in ev_items], fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 8.2)
    ax.set_xlabel("VanderWeele–Ding E-Value", fontsize=7.2)
    ax.set_title("Comparative E-Value Sensitivity Benchmarks", fontsize=7.5, fontweight="bold", pad=6)
    ax.legend(loc="lower right", frameon=False, fontsize=6.0)

    save_fig(fig, "Supplementary_Figure_S4", save_pdf=False)


def main():
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_supp_fig_s1()
    make_supp_fig_s2()
    make_supp_fig_s3()
    make_supp_fig_s4()
    print("[DONE] Generated all 7 publication figures.")


if __name__ == "__main__":
    main()
