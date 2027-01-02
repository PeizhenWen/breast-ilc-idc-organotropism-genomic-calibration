#!/usr/bin/env python3
"""
Deterministic Sensitivity & Reconciliation Engine
Prognostic Miscalibration, Abdominopelvic Organotropism, and Targetable Genomics
in Invasive Lobular versus Invasive Ductal Breast Cancer.

Executes all extended sensitivity, subgroup, and variant-actionability audits
directly from verified primary datasets and frozen summary outputs:
  1. SCAN-B ROR category denominators & 2016-2018 outcome-dependent ascertainment audit
  2. SCAN-B 2010-2015 -> 2016-2018 temporal validation
  3. Strict complete-case nodal/size stratified calibration (no LN/Size fillna, 2,000 bootstraps)
  4. Non-chemotherapy (chemo_any==0) and endocrine-monotherapy calibration sensitivities
  5. Staaf et al. size-integrated ROR-T1 (Prosigna ROR-PT analog) calibration sensitivity
  6. Unpenalized 1-df recalibration (penalizer=0.0) NRI / IPCW-NRI & within-fold C-index audit
  7. Competing-risk Aalen-Johansen CIF calibration sensitivity in SCAN-B pure ILC
  8. MSK-CHORD histology x biopsy-setting interaction, common-population NGS yield,
     ERBB2 hotspot spectrum, and within-ILC vs histology-adjusted CDH1 regression
  9. Gene-by-gene and OncoKB/ESCAT canonical actionable 5-gene composite sensitivity
 10. Harmonized 4-gene/complete 5-gene & receptor-discordance meta-analyses
     (primary n_ILC>=10 excluding ultra-small SMC Korea + Sweeting TACC 5-cohort sensitivity)

Outputs: results/sensitivity_reconciliation.json
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter, CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve()
CODE_DIR = HERE.parent
ROOT_DIR = HERE.parents[1]
RAW_DIR = ROOT_DIR / "raw_data"
RES_DIR = ROOT_DIR / "results"

_ENGINE_PATH = CODE_DIR / "02_analyze_ilc_cohorts.py"
if _ENGINE_PATH is None:
    raise FileNotFoundError("Primary cohort analysis engine not found alongside sensitivity script.")
_spec = importlib.util.spec_from_file_location("ilc_engine", str(_ENGINE_PATH))
eng = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eng)

# Curated canonical OncoKB/ESCAT Tier I/II activating hotspots & LoF rules for 5-gene composite audit
PIK3CA_CANON_HOTSPOTS = {
    "H1047R", "H1047L", "H1047Y", "E545K", "E545A", "E545G", "E545Q", "E545D",
    "E542K", "E542Q", "N345K", "C420R", "Q546K", "Q546R", "Q546E", "Q546P",
    "Q546H", "Q546L", "E726K", "E453K", "E453Q", "G1049R", "M1043I", "M1043V",
    "M1043L", "K111E", "K111N", "R88Q", "G106V", "G106D", "G106R", "E81K",
    "G118D", "E110del", "P539R", "E418K", "E365K", "D350G", "C901F", "T1025A",
    "H1048R", "N1044K",
}
AKT1_CANON_HOTSPOTS = {"E17K", "L52R", "Q79K"}
ESR1_LBD_HOTSPOTS = {
    "D538G", "Y537S", "Y537N", "Y537C", "Y537D", "E380Q", "L536H", "L536R",
    "L536P", "L536Q", "L536_Y537insH", "S463P", "P535H", "V534E", "Y537_D538delinsN",
}
PTEN_CANON_MISSENSE = {
    "R130G", "R130Q", "R130L", "R130P", "R173C", "R173H", "G129E", "G129R",
    "C124R", "C124S", "H93R", "Y68H", "D92G", "Y155C",
}


def _parse_age_band(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.startswith("<"):
        return float(s[1:]) - 2.5
    if s.startswith(">"):
        return float(s[1:]) + 2.5
    if "-" in s:
        a, b = s.split("-")
        return 0.5 * (float(a) + float(b))
    try:
        return float(s)
    except Exception:
        return np.nan


def _boot_oe_citl(t: np.ndarray, e: np.ndarray, pred: np.ndarray, h: float, n_boot: int = 2000, seed: int = 43) -> dict:
    obs, _ = eng.km_risk_at_t(t, e, h)
    exp = float(np.mean(pred))
    oe = obs / exp if exp > 1e-6 else np.nan
    citl = (math.log(-math.log(1.0 - obs)) - math.log(-math.log(1.0 - exp))) if (1e-5 < obs < 0.999 and 1e-5 < exp < 0.999) else np.nan
    rng = np.random.default_rng(seed)
    n = len(t)
    oes, citls = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ob, _ = eng.km_risk_at_t(t[idx], e[idx], h)
        ex = float(np.mean(pred[idx]))
        if ex > 1e-6 and np.isfinite(ob):
            oes.append(ob / ex)
        if 1e-5 < ob < 0.999 and 1e-5 < ex < 0.999:
            citls.append(math.log(-math.log(1.0 - ob)) - math.log(-math.log(1.0 - ex)))
    return {
        "n": int(n),
        "ev_h": int(((t <= h) & (e == 1)).sum()),
        "events_total": int(e.sum()),
        "obs": round(obs, 4),
        "exp": round(exp, 4),
        "oe": round(oe, 3) if np.isfinite(oe) else None,
        "oe_lci": round(float(np.percentile(oes, 2.5)), 3) if oes else None,
        "oe_uci": round(float(np.percentile(oes, 97.5)), 3) if oes else None,
        "citl": round(citl, 3) if np.isfinite(citl) else None,
        "citl_lci": round(float(np.percentile(citls, 2.5)), 3) if citls else None,
        "citl_uci": round(float(np.percentile(citls, 97.5)), 3) if citls else None,
    }


def _eval_model_transfer(df_train: pd.DataFrame, df_eval: pd.DataFrame, feats: list[str],
                         tcol: str = "rfi_yr", ecol: str = "rfi_ev", horizons=(5.0, 8.0),
                         n_boot: int = 2000, seed: int = 43) -> dict:
    cph = CoxPHFitter(penalizer=0.01).fit(df_train[feats + [tcol, ecol]], duration_col=tcol, event_col=ecol)
    sf = cph.predict_survival_function(df_eval[feats], times=list(horizons))
    lp = cph.predict_log_partial_hazard(df_eval[feats]).values
    c_idx = float(concordance_index(df_eval[tcol].values, -lp, df_eval[ecol].values))
    res = {"n_train": int(len(df_train)), "n_eval": int(len(df_eval)), "events_total": int(df_eval[ecol].sum()), "c_index": round(c_idx, 3)}
    for h in horizons:
        pr = 1.0 - sf.loc[h].values
        res[f"{int(h)}yr"] = _boot_oe_citl(df_eval[tcol].values, df_eval[ecol].values, pr, h, n_boot=n_boot, seed=seed)
    return res


def build_canonical_actionable_matrix(mut_path: Path, valid_pids: set[str], cna_path: Path | None = None) -> pd.DataFrame:
    """Build patient-level indicators for curated OncoKB/ESCAT canonical actionable variants across the 5 target genes."""
    pids = sorted(valid_pids)
    out = pd.DataFrame(0, index=pids, columns=[
        "ERBB2_CANON", "PIK3CA_CANON", "AKT1_CANON", "PTEN_CANON", "ESR1_CANON",
    ], dtype=int)
    mdf = pd.read_csv(mut_path, sep="\t", low_memory=False)
    mdf = mdf[mdf["patientId"].astype(str).isin(valid_pids) & (~mdf["mutationType"].isin(eng.NONSYN_EXCLUDE))].copy()
    for _, r in mdf.iterrows():
        pid = str(r["patientId"])
        g = str(r["hugoGeneSymbol"])
        mt = str(r.get("mutationType", ""))
        pc = str(r.get("proteinChange", ""))
        pos_s = r.get("proteinPosStart", np.nan)
        if pid not in out.index:
            continue
        if g == "ERBB2" and pc in eng.ERBB2_ACT_HOTSPOTS:
            out.at[pid, "ERBB2_CANON"] = 1
        elif g == "PIK3CA" and (
            pc in PIK3CA_CANON_HOTSPOTS
            or ("del" in pc and pd.notna(pos_s) and (100 <= float(pos_s) <= 115 or 445 <= float(pos_s) <= 460 or 1040 <= float(pos_s) <= 1052))
        ):
            out.at[pid, "PIK3CA_CANON"] = 1
        elif g == "AKT1" and pc in AKT1_CANON_HOTSPOTS:
            out.at[pid, "AKT1_CANON"] = 1
        elif g == "PTEN" and (mt in eng.LOF_TYPES or pc in PTEN_CANON_MISSENSE):
            out.at[pid, "PTEN_CANON"] = 1
        elif g == "ESR1" and (
            pc in ESR1_LBD_HOTSPOTS
            or (pd.notna(pos_s) and 534 <= float(pos_s) <= 538 and mt in {"Missense_Mutation", "In_Frame_Del", "In_Frame_Ins"})
        ):
            out.at[pid, "ESR1_CANON"] = 1
    if cna_path is not None and cna_path.exists():
        cdf = pd.read_csv(cna_path, sep="\t", low_memory=False)
        cdf = cdf[cdf["patientId"].astype(str).isin(valid_pids) & (cdf["hugoGeneSymbol"] == "PTEN")].copy()
        cdf["val"] = pd.to_numeric(cdf["value"], errors="coerce")
        for pid in cdf.loc[cdf["val"] == -2, "patientId"].astype(str):
            if pid in out.index:
                out.at[pid, "PTEN_CANON"] = 1
    out["COMP5_CANON"] = (out[["ERBB2_CANON", "PIK3CA_CANON", "AKT1_CANON", "PTEN_CANON", "ESR1_CANON"]].sum(axis=1) > 0).astype(int)
    return out


def main():
    mr = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
    out: dict = {"release_version": "1.0", "n_boot": 2000}

    # ------------------------------------------------------------------
    # 1. SCAN-B loading, ROR denominators & 2016-2018 ascertainment audit
    # ------------------------------------------------------------------
    sb_raw = pd.read_excel(RAW_DIR / "primary/scanb_staaf2022_clinical_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")
    sb = sb_raw[sb_raw["Follow.up.cohort"] == True].copy()
    sb["hist_group"] = sb["InvCa.type"].map({
        "Lobular": "Pure_ILC", "Ductal": "Pure_IDC", "Ductal_Lobular": "Mixed_IDC_ILC",
    }).fillna("Other")
    sb["size_mm"] = pd.to_numeric(sb["Size.mm"], errors="coerce")
    sb["ln_pos"] = pd.to_numeric(sb["LN"], errors="coerce")
    sb["nhg_num"] = pd.to_numeric(sb["NHG"], errors="coerce")
    sb["ror_t0"] = pd.to_numeric(sb["NCN.ROR.asT0"], errors="coerce")
    sb["ror_t1"] = pd.to_numeric(sb["NCN.ROR.asT1"], errors="coerce")
    sb["ref_year"] = pd.to_numeric(sb["ReferenceYear"], errors="coerce")
    sb["chemo_any"] = sb["TreatGroup"].astype(str).str.contains("Chemo", na=False).astype(int)
    sb["endo_any"] = sb["TreatGroup"].astype(str).str.contains("Endo", na=False).astype(int)
    sb["rfi_yr"] = pd.to_numeric(sb["RFi_days"], errors="coerce") / 365.25
    sb["rfi_ev"] = pd.to_numeric(sb["RFi_event"], errors="coerce")
    sb["drfi_yr"] = pd.to_numeric(sb["DRFi_days"], errors="coerce") / 365.25
    sb["drfi_ev"] = pd.to_numeric(sb["DRFi_event"], errors="coerce")
    sb["os_yr"] = pd.to_numeric(sb["OS_days"], errors="coerce") / 365.25
    sb["os_ev"] = pd.to_numeric(sb["OS_event"], errors="coerce")

    sb_er = sb[
        (sb["ER"] == "Positive") & (sb["HER2"] == "Negative")
        & sb["hist_group"].isin(["Pure_ILC", "Mixed_IDC_ILC", "Pure_IDC"])
    ].copy()
    sb_er["size_mm_imp"] = sb_er["size_mm"].fillna(sb_er["size_mm"].median())
    sb_er["log_size"] = np.log(np.maximum(sb_er["size_mm_imp"], 1.0))
    sb_er["ln_pos_imp"] = sb_er["ln_pos"].fillna(0.0)

    d_rfi_all = sb_er[sb_er["rfi_yr"].notna() & sb_er["rfi_ev"].notna() & (sb_er["rfi_yr"] > 0.01)].copy()
    d_drfi_all = sb_er[sb_er["drfi_yr"].notna() & sb_er["drfi_ev"].notna() & (sb_er["drfi_yr"] > 0.01)].copy()

    # Exact denominator & follow-up summary
    out["scanb_denominators_and_followup"] = {
        "followup_cohort_n": int(len(sb)),
        "followup_cohort_max_os_yr": round(float(sb["os_yr"].max()), 2),
        "followup_cohort_max_rfi_yr": round(float(sb["rfi_yr"].max()), 2),
        "er_her2n_all3_n": int(len(sb_er)),
        "er_her2n_max_os_yr": round(float(sb_er["os_yr"].max()), 2),
        "er_her2n_max_rfi_yr": round(float(sb_er["rfi_yr"].max()), 2),
        "er_her2n_median_rfi_yr": round(float(sb_er["rfi_yr"].median()), 2),
        "rfi_pure_n": int(d_rfi_all["hist_group"].isin(["Pure_ILC", "Pure_IDC"]).sum()),
        "rfi_mixed_n": int((d_rfi_all["hist_group"] == "Mixed_IDC_ILC").sum()),
        "rfi_all3_n": int(len(d_rfi_all)),
        "drfi_pure_n": int(d_drfi_all["hist_group"].isin(["Pure_ILC", "Pure_IDC"]).sum()),
        "drfi_mixed_n": int((d_drfi_all["hist_group"] == "Mixed_IDC_ILC").sum()),
        "drfi_all3_n": int(len(d_drfi_all)),
    }

    ror_denoms = {}
    for lbl, df_s in [("Full_ER_HER2n", sb_er), ("RFI_analytic", d_rfi_all)]:
        ror_denoms[lbl] = {}
        for hg in ["Pure_IDC", "Mixed_IDC_ILC", "Pure_ILC"]:
            g = df_s[df_s["hist_group"] == hg]
            n_tot = int(len(g))
            n_eval = int(g["NCN.ROR.risk.cat"].notna().sum())
            n_low = int((g["NCN.ROR.risk.cat"] == "Low").sum())
            n_int = int((g["NCN.ROR.risk.cat"] == "Intermediate").sum())
            n_hi = int((g["NCN.ROR.risk.cat"] == "High").sum())
            n_miss = n_tot - n_eval
            n_miss_ln = int(g.loc[g["NCN.ROR.risk.cat"].isna(), "ln_pos"].isna().sum())
            ror_denoms[lbl][hg] = {
                "n_total_cont_ror": n_tot,
                "n_cat_evaluable": n_eval,
                "n_cat_missing": n_miss,
                "n_cat_missing_with_na_ln": n_miss_ln,
                "n_low": n_low,
                "n_intermediate": n_int,
                "n_high": n_hi,
                "pct_low_of_eval": round(n_low / n_eval * 100.0, 2) if n_eval else None,
            }
    out["scanb_ror_denominators"] = ror_denoms

    # 2010-2015 vs 2016-2018 RFI ascertainment audit + temporal validation
    sb_pure = sb_er[sb_er["hist_group"].isin(["Pure_ILC", "Pure_IDC"])]
    asc = {}
    for lbl, yr_mask_all, yr_mask_rfi in [
        ("2010_2015", sb_pure["ref_year"] <= 2015, d_rfi_all["ref_year"] <= 2015),
        ("2016_2018", sb_pure["ref_year"] >= 2016, d_rfi_all["ref_year"] >= 2016),
    ]:
        tot_w = sb_pure[yr_mask_all]
        rfi_w = d_rfi_all[yr_mask_rfi & d_rfi_all["hist_group"].isin(["Pure_ILC", "Pure_IDC"])]
        ilc_w = rfi_w[rfi_w["hist_group"] == "Pure_ILC"]
        idc_w = rfi_w[rfi_w["hist_group"] == "Pure_IDC"]
        ev5_i = int(((ilc_w["rfi_yr"] <= 5.0) & (ilc_w["rfi_ev"] == 1)).sum())
        ev5_d = int(((idc_w["rfi_yr"] <= 5.0) & (idc_w["rfi_ev"] == 1)).sum())
        asc[lbl] = {
            "total_pure_er_her2n": int(len(tot_w)),
            "rfi_recorded_n": int(len(rfi_w)),
            "rfi_completeness_pct": round(len(rfi_w) / len(tot_w) * 100.0, 1),
            "ilc_n": int(len(ilc_w)),
            "idc_n": int(len(idc_w)),
            "ilc_share_pct": round(len(ilc_w) / len(rfi_w) * 100.0, 1),
            "ev5_ilc": ev5_i,
            "ev5_idc": ev5_d,
            "ev5_total": ev5_i + ev5_d,
            "ev5_rate_pct": round((ev5_i + ev5_d) / len(rfi_w) * 100.0, 1),
            "ilc_share_of_ev5_pct": round(ev5_i / max(ev5_i + ev5_d, 1) * 100.0, 1),
        }

    feats = ["ror_t0", "log_size", "ln_pos_imp"]
    d_idc = d_rfi_all[d_rfi_all["hist_group"] == "Pure_IDC"].reset_index(drop=True)
    d_ilc = d_rfi_all[d_rfi_all["hist_group"] == "Pure_ILC"].reset_index(drop=True)

    # Temporal validation: fit IDC 2010-2015 -> evaluate 2016-2018 IDC & ILC
    d_idc_1015 = d_idc[d_idc["ref_year"] <= 2015].reset_index(drop=True)
    d_idc_1618 = d_idc[d_idc["ref_year"] >= 2016].reset_index(drop=True)
    d_ilc_1618 = d_ilc[d_ilc["ref_year"] >= 2016].reset_index(drop=True)
    asc["temporal_val_2010_2015_to_2016_2018"] = {
        "Pure_IDC_2016_2018": _eval_model_transfer(d_idc_1015, d_idc_1618, feats, horizons=(5.0,), n_boot=2000),
        "Pure_ILC_2016_2018": _eval_model_transfer(d_idc_1015, d_ilc_1618, feats, horizons=(5.0,), n_boot=2000),
    }
    out["scanb_2016_2018_ascertainment_and_temporal_val"] = asc

    # ------------------------------------------------------------------
    # 2. Exact replication of SCANB_ROR_Clin_RFI with unpenalized 1-df
    #    recalibration (penalizer=0.0), strict complete-case T1/pN0 strata
    #    (2,000 bootstraps), NRI/IPCW-NRI, and within-fold C-index audit
    # ------------------------------------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=43)
    oof_risk_idc = {5.0: np.zeros(len(d_idc)), 8.0: np.zeros(len(d_idc))}
    for tr, va in skf.split(d_idc, d_idc["rfi_ev"].astype(int)):
        cph_f = CoxPHFitter(penalizer=0.01).fit(d_idc.iloc[tr][feats + ["rfi_yr", "rfi_ev"]], duration_col="rfi_yr", event_col="rfi_ev")
        sf = cph_f.predict_survival_function(d_idc.iloc[va][feats], times=[5.0, 8.0])
        for h in [5.0, 8.0]:
            oof_risk_idc[h][va] = 1.0 - sf.loc[h].values

    cph_full = CoxPHFitter(penalizer=0.01).fit(d_idc[feats + ["rfi_yr", "rfi_ev"]], duration_col="rfi_yr", event_col="rfi_ev")
    lp_ilc = cph_full.predict_log_partial_hazard(d_ilc[feats]).values
    sf_ilc = cph_full.predict_survival_function(d_ilc[feats], times=[5.0, 8.0])
    p_ilc = {h: 1.0 - sf_ilc.loc[h].values for h in [5.0, 8.0]}

    # Strictly unpenalized 1-df recalibration (penalizer=0.0)
    d_ilc_cal = d_ilc.copy()
    d_ilc_cal["idc_lp"] = lp_ilc
    oof_lp_rc = np.zeros(len(d_ilc))
    oof_rc = {5.0: np.zeros(len(d_ilc)), 8.0: np.zeros(len(d_ilc))}
    fold_slopes, fold_c_orig, fold_c_recal = [], [], []
    for tr, va in skf.split(d_ilc_cal, d_ilc_cal["rfi_ev"].astype(int)):
        cph_rc = CoxPHFitter(penalizer=0.0).fit(d_ilc_cal.iloc[tr][["idc_lp", "rfi_yr", "rfi_ev"]], duration_col="rfi_yr", event_col="rfi_ev")
        fold_slopes.append(round(float(cph_rc.params_["idc_lp"]), 3))
        lp_va = cph_rc.predict_log_partial_hazard(d_ilc_cal.iloc[va][["idc_lp"]]).values
        oof_lp_rc[va] = lp_va
        fold_c_orig.append(round(float(concordance_index(d_ilc_cal.iloc[va]["rfi_yr"].values, -d_ilc_cal.iloc[va]["idc_lp"].values, d_ilc_cal.iloc[va]["rfi_ev"].values)), 4))
        fold_c_recal.append(round(float(concordance_index(d_ilc_cal.iloc[va]["rfi_yr"].values, -lp_va, d_ilc_cal.iloc[va]["rfi_ev"].values)), 4))
        sfrc = cph_rc.predict_survival_function(d_ilc_cal.iloc[va][["idc_lp"]], times=[5.0, 8.0])
        for h in [5.0, 8.0]:
            oof_rc[h][va] = 1.0 - sfrc.loc[h].values

    # Strict complete-case 7-stratum 2,000-iteration bootstrap 95% CIs (ZERO missing LN/size in T1/pN0 or pN0!)
    strata_defs = {
        "Size_le20mm_LNneg": lambda df: df["size_mm"].notna() & (df["size_mm"] <= 20) & df["ln_pos"].notna() & (df["ln_pos"] == 0),
        "Size_gt20mm_or_LNpos": lambda df: df["size_mm"].notna() & df["ln_pos"].notna() & ((df["size_mm"] > 20) | (df["ln_pos"] == 1)),
        "LN_Negative": lambda df: df["ln_pos"].notna() & (df["ln_pos"] == 0),
        "LN_Positive": lambda df: df["ln_pos"].notna() & (df["ln_pos"] == 1),
        "ROR_Low": lambda df: df["NCN.ROR.risk.cat"] == "Low",
        "ROR_Intermediate": lambda df: df["NCN.ROR.risk.cat"] == "Intermediate",
        "ROR_High": lambda df: df["NCN.ROR.risk.cat"] == "High",
    }
    strata_cis = {
        "_missing_excluded_from_strict_pathologic_strata": {
            "Pure_ILC_ln_na": int(d_ilc["ln_pos"].isna().sum()),
            "Pure_ILC_size_na": int(d_ilc["size_mm"].isna().sum()),
            "Pure_IDC_ln_na": int(d_idc["ln_pos"].isna().sum()),
            "Pure_IDC_size_na": int(d_idc["size_mm"].isna().sum()),
        }
    }
    for sname, fn in strata_defs.items():
        strata_cis[sname] = {}
        for grp, df_g, p_dict in [("Pure_ILC", d_ilc, p_ilc), ("Pure_IDC", d_idc, oof_risk_idc)]:
            m = fn(df_g).values
            t_s = df_g.loc[m, "rfi_yr"].values
            e_s = df_g.loc[m, "rfi_ev"].values
            b5 = _boot_oe_citl(t_s, e_s, p_dict[5.0][m], 5.0, n_boot=2000, seed=43)
            b8 = _boot_oe_citl(t_s, e_s, p_dict[8.0][m], 8.0, n_boot=2000, seed=43)
            strata_cis[sname][grp] = {
                "n": b5["n"], "events_total": b5["events_total"],
                "ev_5yr": b5["ev_h"], "obs_5yr": b5["obs"], "exp_5yr": b5["exp"],
                "oe_5yr": b5["oe"], "oe_5yr_lci": b5["oe_lci"], "oe_5yr_uci": b5["oe_uci"],
                "ev_8yr": b8["ev_h"], "obs_8yr": b8["obs"], "exp_8yr": b8["exp"],
                "oe_8yr": b8["oe"], "oe_8yr_lci": b8["oe_lci"], "oe_8yr_uci": b8["oe_uci"],
            }
    out["scanb_strata_rfi_cis"] = strata_cis

    # Exact NRI denominators, counts & IPCW-weighted NRI under unpenalized 1-df recalibration
    exact_nri = {
        "recal_penalizer": 0.0,
        "fold_slopes": fold_slopes,
        "mean_within_fold_c_orig": round(float(np.mean(fold_c_orig)), 3),
        "mean_within_fold_c_recal": round(float(np.mean(fold_c_recal)), 3),
        "pooled_oof_c_orig": round(float(concordance_index(d_ilc["rfi_yr"].values, -lp_ilc, d_ilc["rfi_ev"].values)), 3),
        "pooled_oof_c_recal": round(float(concordance_index(d_ilc["rfi_yr"].values, -oof_lp_rc, d_ilc["rfi_ev"].values)), 3),
    }
    for h, thr in [(5.0, 0.05), (8.0, 0.10)]:
        p_old, p_new = p_ilc[h], oof_rc[h]
        t_ev, e_ev = d_ilc["rfi_yr"].values, d_ilc["rfi_ev"].values
        cases = (t_ev <= h) & (e_ev == 1)
        ctrls = t_ev > h
        cens = (t_ev <= h) & (e_ev == 0)
        old_hi, new_hi = p_old >= thr, p_new >= thr
        km_c = KaplanMeierFitter().fit(t_ev, 1 - e_ev)
        t_eval = np.minimum(t_ev, h)
        g_vals = np.array([max(float(km_c.predict(tv)), 0.05) for tv in t_eval])
        known = cases | ctrls
        w = np.zeros_like(t_ev)
        w[cases] = 1.0 / g_vals[cases]
        w[ctrls] = 1.0 / max(float(km_c.predict(h)), 0.05)
        ipcw_ev = float(np.sum(w[cases] * (new_hi[cases].astype(int) - old_hi[cases].astype(int))) / np.sum(w[cases]))
        ipcw_ct = float(np.sum(w[ctrls] * (old_hi[ctrls].astype(int) - new_hi[ctrls].astype(int))) / np.sum(w[ctrls]))
        ipcw_up = float(np.sum(w[known & (~old_hi) & new_hi]) / np.sum(w[known]))
        nri_ev_cc = (((~old_hi) & new_hi & cases).sum() - (old_hi & (~new_hi) & cases).sum()) / cases.sum()
        nri_ne_cc = ((old_hi & (~new_hi) & ctrls).sum() - ((~old_hi) & new_hi & ctrls).sum()) / ctrls.sum()
        exact_nri[f"{int(h)}yr"] = {
            "threshold": thr,
            "n_total": int(len(d_ilc)),
            "n_cases": int(cases.sum()),
            "n_ctrls": int(ctrls.sum()),
            "n_censored_before_h": int(cens.sum()),
            "cases_up": int(((~old_hi) & new_hi & cases).sum()),
            "cases_down": int((old_hi & (~new_hi) & cases).sum()),
            "ctrls_up": int(((~old_hi) & new_hi & ctrls).sum()),
            "ctrls_down": int((old_hi & (~new_hi) & ctrls).sum()),
            "cens_up": int(((~old_hi) & new_hi & cens).sum()),
            "cens_down": int((old_hi & (~new_hi) & cens).sum()),
            "all_up": int(((~old_hi) & new_hi).sum()),
            "all_down": int((old_hi & (~new_hi)).sum()),
            "nri_events_complete_case": round(float(nri_ev_cc), 4),
            "nri_nonevents_complete_case": round(float(nri_ne_cc), 4),
            "nri_total_complete_case": round(float(nri_ev_cc + nri_ne_cc), 4),
            "pct_all_up": round(float(((~old_hi) & new_hi).mean() * 100.0), 1),
            "ipcw_nri_events": round(ipcw_ev, 4),
            "ipcw_nri_nonevents": round(ipcw_ct, 4),
            "ipcw_nri_total": round(ipcw_ev + ipcw_ct, 4),
            "ipcw_pct_up": round(ipcw_up * 100.0, 1),
        }
    out["scanb_exact_nri_audit"] = exact_nri

    # ------------------------------------------------------------------
    # 3. SCAN-B non-chemotherapy (chemo_any==0) & endocrine-monotherapy
    #    (endo_any==1 & chemo_any==0) calibration sensitivities (2,000 boot)
    # ------------------------------------------------------------------
    endo_sens = {}
    for lbl, sub_mask in [
        ("No_Chemotherapy", d_rfi_all["chemo_any"] == 0),
        ("Endocrine_Monotherapy", (d_rfi_all["chemo_any"] == 0) & (d_rfi_all["endo_any"] == 1)),
    ]:
        sub = d_rfi_all[sub_mask].copy()
        s_ilc = sub[sub["hist_group"] == "Pure_ILC"].reset_index(drop=True)
        s_idc = sub[sub["hist_group"] == "Pure_IDC"].reset_index(drop=True)
        s_ilc_low = s_ilc[s_ilc["NCN.ROR.risk.cat"] == "Low"].reset_index(drop=True)
        s_ilc_t1n0 = s_ilc[s_ilc["size_mm"].notna() & (s_ilc["size_mm"] <= 20) & s_ilc["ln_pos"].notna() & (s_ilc["ln_pos"] == 0)].reset_index(drop=True)
        endo_sens[lbl] = {
            "n_ilc": int(len(s_ilc)),
            "n_idc": int(len(s_idc)),
            "pct_of_rfi_ilc": round(len(s_ilc) / len(d_ilc) * 100.0, 1),
            "pct_of_rfi_idc": round(len(s_idc) / len(d_idc) * 100.0, 1),
            "overall_all_idc_model": _eval_model_transfer(d_idc, s_ilc, feats, n_boot=2000),
            "overall_subgroup_refit_idc_model": _eval_model_transfer(s_idc, s_ilc, feats, n_boot=2000),
            "ror_low_all_idc_model": _eval_model_transfer(d_idc, s_ilc_low, feats, n_boot=2000),
            "strict_t1_pn0_all_idc_model": _eval_model_transfer(d_idc, s_ilc_t1n0, feats, n_boot=2000),
        }
    out["scanb_no_chemo_and_endocrine_only"] = endo_sens

    # ------------------------------------------------------------------
    # 4. Staaf et al. size-integrated ROR-T1 (Prosigna ROR-PT analog)
    # ------------------------------------------------------------------
    d_ilc_1015 = d_ilc[d_ilc["ref_year"] <= 2015].reset_index(drop=True)
    d_ilc_t1n0 = d_ilc[d_ilc["size_mm"].notna() & (d_ilc["size_mm"] <= 20) & d_ilc["ln_pos"].notna() & (d_ilc["ln_pos"] == 0)].reset_index(drop=True)
    d_ilc_low = d_ilc[d_ilc["NCN.ROR.risk.cat"] == "Low"].reset_index(drop=True)
    out["scanb_ror_t1_sensitivity"] = {
        "ROR_T1_plus_LN_All_ILC": _eval_model_transfer(d_idc, d_ilc, ["ror_t1", "ln_pos_imp"], n_boot=2000),
        "ROR_T1_plus_LN_2010_2015_ILC": _eval_model_transfer(d_idc_1015, d_ilc_1015, ["ror_t1", "ln_pos_imp"], n_boot=2000),
        "ROR_T1_plus_LN_Strict_T1_pN0_ILC": _eval_model_transfer(d_idc, d_ilc_t1n0, ["ror_t1", "ln_pos_imp"], n_boot=2000),
        "ROR_T1_plus_LN_ROR_Low_ILC": _eval_model_transfer(d_idc, d_ilc_low, ["ror_t1", "ln_pos_imp"], n_boot=2000),
        "ROR_T1_plus_Size_LN_All_ILC": _eval_model_transfer(d_idc, d_ilc, ["ror_t1", "log_size", "ln_pos_imp"], n_boot=2000),
        "ROR_T1_plus_Size_LN_2010_2015_ILC": _eval_model_transfer(d_idc_1015, d_ilc_1015, ["ror_t1", "log_size", "ln_pos_imp"], n_boot=2000),
    }

    # ------------------------------------------------------------------
    # 5. Competing-risk Aalen-Johansen CIF calibration in SCAN-B pure ILC
    # ------------------------------------------------------------------
    cr_cal = {}
    for ep, tcol, ecol, df_ep_all in [("RFI", "rfi_yr", "rfi_ev", d_rfi_all), ("DRFI", "drfi_yr", "drfi_ev", d_drfi_all)]:
        df_i = df_ep_all[df_ep_all["hist_group"] == "Pure_ILC"].reset_index(drop=True)
        df_d = df_ep_all[df_ep_all["hist_group"] == "Pure_IDC"].reset_index(drop=True)
        cph_ep = CoxPHFitter(penalizer=0.01).fit(df_d[feats + [tcol, ecol]], duration_col=tcol, event_col=ecol)
        sf_ep = cph_ep.predict_survival_function(df_i[feats], times=[5.0, 8.0])
        comp_d = ((df_i[ecol] == 0) & (df_i["os_ev"] == 1) & (np.abs(df_i["os_yr"] - df_i[tcol]) < 0.1)).astype(int)
        df_i["cr_status"] = np.where(df_i[ecol] == 1, 1, np.where(comp_d == 1, 2, 0))
        aj = AalenJohansenFitter(calculate_variance=False).fit(df_i[tcol], df_i["cr_status"], event_of_interest=1)
        cr_cal[ep] = {
            "n_ilc": int(len(df_i)),
            "n_events": int((df_i["cr_status"] == 1).sum()),
            "n_competing_deaths": int((df_i["cr_status"] == 2).sum()),
        }
        for h in [5.0, 8.0]:
            km_r, _ = eng.km_risk_at_t(df_i[tcol].values, df_i[ecol].values, h)
            idx_h = aj.cumulative_density_.index[aj.cumulative_density_.index <= h]
            aj_r = float(aj.cumulative_density_.loc[idx_h[-1]].iloc[0])
            exp_r = float(np.mean(1.0 - sf_ep.loc[h].values))
            cr_cal[ep][f"{int(h)}yr"] = {
                "km_obs_pct": round(km_r * 100.0, 2),
                "aj_cif_obs_pct": round(aj_r * 100.0, 2),
                "exp_cox_pct": round(exp_r * 100.0, 2),
                "oe_km": round(km_r / exp_r, 3),
                "oe_aj_cif": round(aj_r / exp_r, 3),
            }
    out["scanb_competing_risk_calibration"] = cr_cal

    # ------------------------------------------------------------------
    # 6. Genomics: MSK histology x setting, NGS common-population yield,
    #    ERBB2 hotspot spectrum, within-ILC & histology-adjusted CDH1,
    #    gene-by-gene & canonical actionable 5-gene sensitivity,
    #    harmonized composites, and receptor-discordance sensitivities
    #    (primary n_ILC>=10 [k=4/3] + Sweeting TACC [k=5/4])
    # ------------------------------------------------------------------
    mkp = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_clinical_patient.tsv", sep="\t", low_memory=False)
    mks = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_clinical_sample.tsv", sep="\t", low_memory=False)
    mk = mkp.merge(mks, on="PATIENT_ID", how="inner")
    mk["hist_group"] = mk["CANCER_TYPE_DETAILED"].map({
        "Breast Invasive Lobular Carcinoma": "Pure_ILC",
        "Breast Invasive Ductal Carcinoma": "Pure_IDC",
        "Breast Mixed Ductal and Lobular Carcinoma": "Mixed_IDC_ILC",
    }).fillna("Other")
    mk["age"] = pd.to_numeric(mk["CURRENT_AGE_DEID"], errors="coerce")
    mk["is_met_sample"] = (mk["SAMPLE_TYPE"] == "Metastasis").astype(int)
    mk_hr = mk[(mk["HR"] == "Yes") & (mk["HER2"] == "No") & mk["hist_group"].isin(["Pure_ILC", "Pure_IDC"])].drop_duplicates("PATIENT_ID").copy()
    msk_pids = set(mk_hr["PATIENT_ID"])
    _, msk_spec, _ = eng.build_mutation_matrix(
        RAW_DIR / "primary/msk_chord_2024_breast_mutations_42genes.tsv", msk_pids,
        RAW_DIR / "primary/msk_chord_2024_breast_cna_42genes.tsv",
    )
    msk_canon = build_canonical_actionable_matrix(
        RAW_DIR / "primary/msk_chord_2024_breast_mutations_42genes.tsv", msk_pids,
        RAW_DIR / "primary/msk_chord_2024_breast_cna_42genes.tsv",
    )
    msk_df = mk_hr.set_index("PATIENT_ID").join(msk_spec).join(msk_canon)
    msk_df["is_ilc"] = (msk_df["hist_group"] == "Pure_ILC").astype(int)
    msk_df["age_clean"] = msk_df["age"].fillna(msk_df["age"].median())
    msk_df["is_met"] = msk_df["is_met_sample"].astype(int)
    msk_df["ilc_x_met"] = msk_df["is_ilc"] * msk_df["is_met"]
    msk_df["COMP_4GENE_MUT"] = ((msk_df["ERBB2_ACT_MUT"] == 1) | (msk_df["PIK3CA_MUT"] == 1) | (msk_df["AKT1_MUT"] == 1) | (msk_df["PTEN_MUT"] == 1)).astype(int)
    assert int((msk_df["is_ilc"] == 1).sum()) == 472 and int((msk_df["is_ilc"] == 0).sum()) == 2120

    int_out = {}
    for ev in ["ONCOKB_L12_ANY", "COMP5_CANON", "ERBB2_ACT_MUT", "ERBB2_CANONICAL_HOTSPOT", "PIK3CA_MUT", "ESR1_MUT"]:
        fl = eng.firth_logistic(msk_df[["is_ilc", "is_met", "ilc_x_met", "age_clean"]], msk_df[ev].values, "ilc_x_met")
        int_out[ev] = {
            "interaction_or": round(fl["or"], 3), "interaction_lci": round(fl["lci"], 3),
            "interaction_uci": round(fl["uci"], 3), "interaction_p": round(fl["p"], 5),
        }
    out["msk_histology_x_setting_interaction"] = int_out

    ngs_audit = {}
    for lbl, sub in [("Metastatic_921", msk_df[msk_df["is_met"] == 1]), ("Overall_2592", msk_df)]:
        n_tot = len(sub)
        ilc = sub[sub["is_ilc"] == 1]
        idc = sub[sub["is_ilc"] == 0]
        p_all = float(sub["ONCOKB_L12_ANY"].mean())
        p_ilc = float(ilc["ONCOKB_L12_ANY"].mean())
        p_idc = float(idc["ONCOKB_L12_ANY"].mean())
        pt = 0.10
        odds = pt / (1.0 - pt)
        ngs_audit[lbl] = {
            "n_tot": int(n_tot), "n_ilc": int(len(ilc)), "n_idc": int(len(idc)),
            "idc_share_pct": round(len(idc) / n_tot * 100.0, 1),
            "k_ilc": int(ilc["ONCOKB_L12_ANY"].sum()), "k_idc": int(idc["ONCOKB_L12_ANY"].sum()),
            "p_all_pct": round(p_all * 100.0, 2), "p_ilc_pct": round(p_ilc * 100.0, 2), "p_idc_pct": round(p_idc * 100.0, 2),
            "subgroup_nb_ilc_10pct": round(p_ilc - (1.0 - p_ilc) * odds, 4),
            "subgroup_nb_idc_10pct": round(p_idc - (1.0 - p_idc) * odds, 4),
            "common_pop_seq_all_10pct": round(p_all - (1.0 - p_all) * odds, 4),
            "common_pop_seq_ilc_only_10pct": round(
                (ilc["ONCOKB_L12_ANY"].sum() / n_tot) - ((len(ilc) - ilc["ONCOKB_L12_ANY"].sum()) / n_tot) * odds, 4
            ),
        }
    out["msk_ngs_yield_audit"] = ngs_audit

    # Metastatic & overall gene-by-gene + canonical actionable 5-gene breakdown
    canon_audit = {}
    for lbl, sub, covs in [
        ("MSK_Metastatic_921", msk_df[msk_df["is_met"] == 1], ["is_ilc", "age_clean"]),
        ("MSK_Overall_2592", msk_df, ["is_ilc", "age_clean", "is_met"]),
    ]:
        canon_audit[lbl] = {}
        ilc = sub[sub["is_ilc"] == 1]
        idc = sub[sub["is_ilc"] == 0]
        for col in [
            "PIK3CA_MUT", "PIK3CA_CANON", "ESR1_MUT", "ESR1_CANON",
            "PTEN_ALT", "PTEN_CANON", "ERBB2_ACT_MUT", "ERBB2_CANON",
            "AKT1_MUT", "AKT1_CANON", "ONCOKB_L12_ANY", "COMP5_CANON",
        ]:
            fl = eng.firth_logistic(sub[covs], sub[col].values, "is_ilc")
            canon_audit[lbl][col] = {
                "ilc_k": int(ilc[col].sum()), "ilc_n": int(len(ilc)), "ilc_pct": round(float(ilc[col].mean() * 100.0), 2),
                "idc_k": int(idc[col].sum()), "idc_n": int(len(idc)), "idc_pct": round(float(idc[col].mean() * 100.0), 2),
                "aor": round(fl["or"], 2), "lci": round(fl["lci"], 2), "uci": round(fl["uci"], 2), "p": round(fl["p"], 6),
            }
    # Gustave Roussy canonical actionable 5-gene sensitivity
    igr = pd.read_csv(RAW_DIR / "validation/brca_igr_2015_clinical_patient.tsv", sep="\t", comment="#", low_memory=False).merge(
        pd.read_csv(RAW_DIR / "validation/brca_igr_2015_clinical_sample.tsv", sep="\t", comment="#", low_memory=False), on="PATIENT_ID"
    )
    igr_hr = igr[igr["IHC_HER2"] == "HR+/HER2-"].copy()
    igr_pids = set(igr_hr["PATIENT_ID"])
    _, igr_spec, _ = eng.build_mutation_matrix(RAW_DIR / "validation/brca_igr_2015_mutations_42genes.tsv", igr_pids, RAW_DIR / "validation/brca_igr_2015_cna_42genes.tsv")
    igr_canon = build_canonical_actionable_matrix(RAW_DIR / "validation/brca_igr_2015_mutations_42genes.tsv", igr_pids, RAW_DIR / "validation/brca_igr_2015_cna_42genes.tsv")
    igr_df = igr_hr.set_index("PATIENT_ID").join(igr_spec).join(igr_canon)
    fl_igr_c = eng.firth_logistic(igr_df[["CDH1_ANY"]], igr_df["COMP5_CANON"].values, "CDH1_ANY")
    igr_m1 = igr_df[igr_df["CDH1_ANY"] == 1]["COMP5_CANON"]
    igr_m0 = igr_df[igr_df["CDH1_ANY"] == 0]["COMP5_CANON"]
    canon_audit["IGR_France_CDH1_143"] = {
        "cdh1_mut_k": int(igr_m1.sum()), "cdh1_mut_n": int(len(igr_m1)), "cdh1_mut_pct": round(float(igr_m1.mean() * 100.0), 1),
        "cdh1_wt_k": int(igr_m0.sum()), "cdh1_wt_n": int(len(igr_m0)), "cdh1_wt_pct": round(float(igr_m0.mean() * 100.0), 1),
        "or": round(fl_igr_c["or"], 2), "lci": round(fl_igr_c["lci"], 2), "uci": round(fl_igr_c["uci"], 2), "p": round(fl_igr_c["p"], 5),
    }
    out["canonical_actionable_5gene_sensitivity"] = canon_audit

    # Metastatic canonical hotspot prevalence & NNS + exact all-ILC vs met-ILC variant spectrum
    met_df = msk_df[msk_df["is_met"] == 1]
    fl_mhs = eng.firth_logistic(met_df[["is_ilc", "age_clean"]], met_df["ERBB2_CANONICAL_HOTSPOT"].values, "is_ilc")
    m_ilc_hs = int(met_df.loc[met_df["is_ilc"] == 1, "ERBB2_CANONICAL_HOTSPOT"].sum())
    m_idc_hs = int(met_df.loc[met_df["is_ilc"] == 0, "ERBB2_CANONICAL_HOTSPOT"].sum())
    msk_mut = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_mutations_42genes.tsv", sep="\t", low_memory=False)
    e2m = msk_mut[(msk_mut["hugoGeneSymbol"] == "ERBB2") & (~msk_mut["mutationType"].isin(eng.NONSYN_EXCLUDE))].merge(
        mk_hr[["PATIENT_ID", "hist_group", "SAMPLE_TYPE"]], left_on="patientId", right_on="PATIENT_ID"
    )
    e2m["is_hs"] = e2m["proteinChange"].isin(eng.ERBB2_ACT_HOTSPOTS)
    e2m["is_dom"] = e2m["is_hs"] | (
        e2m["mutationType"].isin({"Missense_Mutation", "In_Frame_Ins", "In_Frame_Del"})
        & e2m["proteinPosStart"].notna()
        & (e2m["proteinPosStart"].between(300, 320) | e2m["proteinPosStart"].between(670, 910))
    )
    e2_ilc_all = e2m[(e2m["hist_group"] == "Pure_ILC") & e2m["is_dom"]]
    e2_ilc_met = e2_ilc_all[e2_ilc_all["SAMPLE_TYPE"] == "Metastasis"]
    out["msk_erbb2_spectrum_and_nns"] = {
        "all_472_ilc_domain_variants": int(len(e2_ilc_all)),
        "all_472_ilc_domain_patients": int(e2_ilc_all["PATIENT_ID"].nunique()),
        "all_472_ilc_hotspot_variants": int(e2_ilc_all["is_hs"].sum()),
        "all_472_ilc_hotspot_patients": int(e2_ilc_all[e2_ilc_all["is_hs"]]["PATIENT_ID"].nunique()),
        "all_472_top5_counts": dict(list(e2_ilc_all["proteinChange"].value_counts().head(5).items())),
        "met_197_ilc_domain_variants": int(len(e2_ilc_met)),
        "met_197_ilc_domain_patients": int(e2_ilc_met["PATIENT_ID"].nunique()),
        "met_197_ilc_hotspot_patients": m_ilc_hs,
        "met_197_ilc_top_counts": e2_ilc_met["proteinChange"].value_counts().to_dict(),
        "met_canonical_hotspot": {
            "ilc_k": m_ilc_hs, "ilc_n": 197, "ilc_pct": round(m_ilc_hs / 197 * 100.0, 2), "ilc_nns": round(197 / m_ilc_hs, 2),
            "idc_k": m_idc_hs, "idc_n": 724, "idc_pct": round(m_idc_hs / 724 * 100.0, 2), "idc_nns": round(724 / m_idc_hs, 2),
            "aor": round(fl_mhs["or"], 2), "lci": round(fl_mhs["lci"], 2), "uci": round(fl_mhs["uci"], 2), "p": round(fl_mhs["p"], 5),
        },
    }

    # Within-ILC and collinearity-cautioned histology-adjusted CDH1 association
    cdh1_sens = {}
    ilc_only = msk_df[msk_df["is_ilc"] == 1]
    for ev in ["ERBB2_ACT_MUT", "ERBB2_CANONICAL_HOTSPOT", "ONCOKB_L12_ANY", "COMP5_CANON", "TBX3_MUT", "PIK3CA_MUT", "FOXA1_MUT"]:
        fl_w = eng.firth_logistic(ilc_only[["CDH1_ANY", "age_clean", "is_met"]], ilc_only[ev].values, "CDH1_ANY")
        fl_h = eng.firth_logistic(msk_df[["CDH1_ANY", "is_ilc", "age_clean", "is_met"]], msk_df[ev].values, "CDH1_ANY")
        cdh1_sens[ev] = {
            "within_ilc_aor": round(fl_w["or"], 2), "within_ilc_lci": round(fl_w["lci"], 2),
            "within_ilc_uci": round(fl_w["uci"], 2), "within_ilc_p": round(fl_w["p"], 5),
            "hist_adj_aor": round(fl_h["or"], 2), "hist_adj_lci": round(fl_h["lci"], 2),
            "hist_adj_uci": round(fl_h["uci"], 2), "hist_adj_p": round(fl_h["p"], 5),
        }
    out["msk_cdh1_within_and_hist_adj"] = cdh1_sens

    # Non-MSK cohorts for harmonized composite, canonical composite & receptor-discordance sensitivities
    # METABRIC
    mp = pd.read_csv(RAW_DIR / "primary/brca_metabric_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    ms = pd.read_csv(RAW_DIR / "primary/brca_metabric_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    mb = mp.merge(ms, on="PATIENT_ID", how="inner")
    mb["hist_group"] = mb["CANCER_TYPE_DETAILED"].map({"Breast Invasive Lobular Carcinoma": "Pure_ILC", "Breast Invasive Ductal Carcinoma": "Pure_IDC"}).fillna("Other")
    mb["age"] = pd.to_numeric(mb["AGE_AT_DIAGNOSIS"], errors="coerce")
    mb_er = mb[(mb["ER_STATUS"] == "Positive") & (mb["HER2_STATUS"] == "Negative")].copy()
    mb_valid = (
        set(pd.read_csv(RAW_DIR / "primary/brca_metabric_mutations_42genes.tsv", sep="\t", low_memory=False)["patientId"].astype(str))
        | set(pd.read_csv(RAW_DIR / "primary/brca_metabric_cna_42genes.tsv", sep="\t", low_memory=False)["patientId"].astype(str))
    ) & set(mb_er["PATIENT_ID"].astype(str))
    _, mb_spec, _ = eng.build_mutation_matrix(RAW_DIR / "primary/brca_metabric_mutations_42genes.tsv", mb_valid, RAW_DIR / "primary/brca_metabric_cna_42genes.tsv")
    mb_canon = build_canonical_actionable_matrix(RAW_DIR / "primary/brca_metabric_mutations_42genes.tsv", mb_valid, RAW_DIR / "primary/brca_metabric_cna_42genes.tsv")
    mb_df = mb_er[mb_er["PATIENT_ID"].isin(mb_valid) & mb_er["hist_group"].isin(["Pure_ILC", "Pure_IDC"])].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID").join(mb_spec).join(mb_canon)
    mb_df["is_ilc"] = (mb_df["hist_group"] == "Pure_ILC").astype(int)
    mb_df["age_clean"] = mb_df["age"].fillna(mb_df["age"].median())
    mb_df["COMP_4GENE_MUT"] = ((mb_df["ERBB2_ACT_MUT"] == 1) | (mb_df["PIK3CA_MUT"] == 1) | (mb_df["AKT1_MUT"] == 1) | (mb_df["PTEN_MUT"] == 1)).astype(int)

    # TCGA
    tcp = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    tcs = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    tc = tcp.merge(tcs, on="PATIENT_ID", how="inner")
    tc["hist_group"] = tc["ONCOTREE_CODE"].map({"ILC": "Pure_ILC", "IDC": "Pure_IDC"}).fillna("Other")
    tc.loc[tc["ICD_O_3_HISTOLOGY"].astype(str).str.startswith("8522"), "hist_group"] = "Mixed_IDC_ILC"
    tc["age"] = pd.to_numeric(tc["AGE"], errors="coerce")
    t15 = pd.read_csv(RAW_DIR / "validation/brca_tcga_pub2015_clinical_patient.tsv", sep="\t", comment="#", low_memory=False).merge(
        pd.read_csv(RAW_DIR / "validation/brca_tcga_pub2015_clinical_sample.tsv", sep="\t", comment="#", low_memory=False), on="PATIENT_ID", how="inner"
    ).drop_duplicates("PATIENT_ID")
    tc = tc.merge(t15[["PATIENT_ID", "ER_STATUS_BY_IHC", "PR_STATUS_BY_IHC", "IHC_HER2", "HER2_FISH_STATUS"]], on="PATIENT_ID", how="left")
    tc["ihc_er_her2n"] = (tc["ER_STATUS_BY_IHC"] == "Positive") & (tc["IHC_HER2"] != "Positive") & (tc["HER2_FISH_STATUS"] != "Positive")
    tc["pam50_fallback"] = tc["ER_STATUS_BY_IHC"].isna() & tc["SUBTYPE"].isin(["BRCA_LumA", "BRCA_LumB"])
    tc["is_er_her2n"] = tc["ihc_er_her2n"] | tc["pam50_fallback"]
    tc_valid = (
        set(pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_mutations_42genes.tsv", sep="\t", low_memory=False)["patientId"].astype(str))
        | set(tc.loc[pd.to_numeric(tc["TMB_NONSYNONYMOUS"], errors="coerce").notna(), "PATIENT_ID"].astype(str))
    ) & set(tc["PATIENT_ID"].astype(str))
    _, tc_spec, _ = eng.build_mutation_matrix(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_mutations_42genes.tsv", tc_valid, RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_gistic_42genes.tsv")
    tc_canon = build_canonical_actionable_matrix(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_mutations_42genes.tsv", tc_valid, RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_gistic_42genes.tsv")
    tc_df = tc[tc["is_er_her2n"] & tc["PATIENT_ID"].isin(tc_valid) & tc["hist_group"].isin(["Pure_ILC", "Pure_IDC"])].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID").join(tc_spec).join(tc_canon)
    tc_df["is_ilc"] = (tc_df["hist_group"] == "Pure_ILC").astype(int)
    tc_df["age_clean"] = tc_df["age"].fillna(tc_df["age"].median())
    tc_df["COMP_4GENE_MUT"] = ((tc_df["ERBB2_ACT_MUT"] == 1) | (tc_df["PIK3CA_MUT"] == 1) | (tc_df["AKT1_MUT"] == 1) | (tc_df["PTEN_MUT"] == 1)).astype(int)

    # MBCProject
    mbcp = pd.read_csv(RAW_DIR / "validation/brca_mbcproject_2022_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    mbcp["hist_group"] = mbcp["DX_HISTOLOGY"].map({"ILC": "Pure_ILC", "IDC": "Pure_IDC"}).fillna("Other")
    mbcp["age"] = mbcp["AGE_AT_DIAGNOSIS"].apply(_parse_age_band)
    mbcp["is_er_her2n"] = (mbcp["DX_ER"] == "POSITIVE") & (mbcp["DX_HER2OVERALL"] == "NEGATIVE")
    mbc_pids = set(mbcp["PATIENT_ID"])
    _, mbc_spec, _ = eng.build_mutation_matrix(RAW_DIR / "validation/brca_mbcproject_2022_mutations_42genes.tsv", mbc_pids, RAW_DIR / "validation/brca_mbcproject_2022_gistic_42genes.tsv")
    mbc_canon = build_canonical_actionable_matrix(RAW_DIR / "validation/brca_mbcproject_2022_mutations_42genes.tsv", mbc_pids, RAW_DIR / "validation/brca_mbcproject_2022_gistic_42genes.tsv")
    mbc_df = mbcp[mbcp["is_er_her2n"] & mbcp["hist_group"].isin(["Pure_ILC", "Pure_IDC"])].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID").join(mbc_spec).join(mbc_canon)
    mbc_df["is_ilc"] = (mbc_df["hist_group"] == "Pure_ILC").astype(int)
    mbc_df["age_clean"] = mbc_df["age"].fillna(mbc_df["age"].median())
    mbc_df["COMP_4GENE_MUT"] = ((mbc_df["ERBB2_ACT_MUT"] == 1) | (mbc_df["PIK3CA_MUT"] == 1) | (mbc_df["AKT1_MUT"] == 1) | (mbc_df["PTEN_MUT"] == 1)).astype(int)

    # SMC Korea (n_ILC = 6; Sweeting TACC sensitivity only)
    smc = pd.read_csv(RAW_DIR / "validation/brca_smc_2018_clinical_patient.tsv", sep="\t", comment="#", low_memory=False).merge(
        pd.read_csv(RAW_DIR / "validation/brca_smc_2018_clinical_sample.tsv", sep="\t", comment="#", low_memory=False), on="PATIENT_ID"
    )
    smc["hist_group"] = smc["ONCOTREE_CODE"].map({"ILC": "Pure_ILC", "IDC": "Pure_IDC"}).fillna("Other")
    smc["is_er_her2n"] = (smc["SUBTYPE_CONSENSUS"] == "ER+") & (~smc["IHC_SUBTYPE"].astype(str).str.contains("HER2", case=False, na=False))
    smc_valid = (
        set(pd.read_csv(RAW_DIR / "validation/brca_smc_2018_mutations_42genes.tsv", sep="\t", low_memory=False)["patientId"].astype(str))
        | set(smc.loc[pd.to_numeric(smc["TMB_NONSYNONYMOUS"], errors="coerce").notna(), "PATIENT_ID"].astype(str))
    ) & set(smc["PATIENT_ID"].astype(str))
    _, smc_spec, _ = eng.build_mutation_matrix(RAW_DIR / "validation/brca_smc_2018_mutations_42genes.tsv", smc_valid, None)
    smc_canon = build_canonical_actionable_matrix(RAW_DIR / "validation/brca_smc_2018_mutations_42genes.tsv", smc_valid, None)
    smc_df = smc[smc["is_er_her2n"] & smc["PATIENT_ID"].isin(smc_valid) & smc["hist_group"].isin(["Pure_ILC", "Pure_IDC"])].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID").join(smc_spec).join(smc_canon)
    smc_df["is_ilc"] = (smc_df["hist_group"] == "Pure_ILC").astype(int)
    smc_df["COMP_4GENE_MUT"] = ((smc_df["ERBB2_ACT_MUT"] == 1) | (smc_df["PIK3CA_MUT"] == 1) | (smc_df["AKT1_MUT"] == 1) | (smc_df["PTEN_MUT"] == 1)).astype(int)

    # Pooled 4-gene mut-only & canonical 5-gene composites (primary n_ILC>=10 [k=4/3] + TACC-SMC [k=5/4])
    comp4_per_cohort, canon5_per_cohort = {}, {}
    le4_p, se4_p, le4_pnm, se4_pnm, le4_t, se4_t, le4_tnm, se4_tnm = [], [], [], [], [], [], [], []
    lec5_p, sec5_p, lec5_pnm, sec5_pnm = [], [], [], []
    for cname, cdf, covs, is_msk, primary_ok in [
        ("MSK-CHORD", msk_df, ["is_ilc", "age_clean", "is_met"], True, True),
        ("METABRIC", mb_df, ["is_ilc", "age_clean"], False, True),
        ("TCGA_PanCanAtlas", tc_df, ["is_ilc", "age_clean"], False, True),
        ("MBCProject", mbc_df, ["is_ilc", "age_clean"], False, True),
        ("SMC_Korea", smc_df, None, False, False),
    ]:
        for col, store, list_pack in [
            ("COMP_4GENE_MUT", comp4_per_cohort, (le4_p, se4_p, le4_pnm, se4_pnm, le4_t, se4_t, le4_tnm, se4_tnm)),
            ("COMP5_CANON", canon5_per_cohort, (lec5_p, sec5_p, lec5_pnm, sec5_pnm, None, None, None, None)),
        ]:
            ilc_k, ilc_n = int(cdf.loc[cdf["is_ilc"] == 1, col].sum()), int((cdf["is_ilc"] == 1).sum())
            idc_k, idc_n = int(cdf.loc[cdf["is_ilc"] == 0, col].sum()), int((cdf["is_ilc"] == 0).sum())
            if primary_ok:
                fl = eng.firth_logistic(cdf[covs], cdf[col].values, "is_ilc")
                lor, se = fl["log_or"], fl["se"]
                store[cname] = {
                    "ilc_k": ilc_k, "ilc_n": ilc_n, "ilc_pct": round(ilc_k / ilc_n * 100.0, 2),
                    "idc_k": idc_k, "idc_n": idc_n, "idc_pct": round(idc_k / idc_n * 100.0, 2),
                    "aor": round(fl["or"], 3), "lci": round(fl["lci"], 3), "uci": round(fl["uci"], 3), "p": round(fl["p"], 5),
                }
                list_pack[0].append(lor); list_pack[1].append(se)
                if not is_msk:
                    list_pack[2].append(lor); list_pack[3].append(se)
                if list_pack[4] is not None:
                    list_pack[4].append(lor); list_pack[5].append(se)
                    if not is_msk:
                        list_pack[6].append(lor); list_pack[7].append(se)
            else:
                lor, se = eng.tacc_log_or(ilc_k, ilc_n - ilc_k, idc_k, idc_n - idc_k)
                store[cname] = {
                    "ilc_k": ilc_k, "ilc_n": ilc_n, "ilc_pct": round(ilc_k / ilc_n * 100.0, 2),
                    "idc_k": idc_k, "idc_n": idc_n, "idc_pct": round(idc_k / idc_n * 100.0, 2),
                    "tacc_or": round(math.exp(lor), 3) if lor is not None else None,
                    "tacc_lci": round(math.exp(lor - 1.96 * se), 3) if lor is not None else None,
                    "tacc_uci": round(math.exp(lor + 1.96 * se), 3) if lor is not None else None,
                }
                if list_pack[4] is not None and lor is not None:
                    list_pack[4].append(lor); list_pack[5].append(se)
                    list_pack[6].append(lor); list_pack[7].append(se)

    le5c_all = [mr["genomics_by_cohort"][c]["events"]["ONCOKB_L12_ANY"]["log_or"] for c in ["MSK-CHORD", "TCGA_PanCanAtlas", "MBCProject"]]
    se5c_all = [mr["genomics_by_cohort"][c]["events"]["ONCOKB_L12_ANY"]["se"] for c in ["MSK-CHORD", "TCGA_PanCanAtlas", "MBCProject"]]

    out["harmonized_composite_sensitivity"] = {
        "per_cohort_4gene_mut": comp4_per_cohort,
        "pooled_4gene_mut_primary_k4": eng.dersimonian_laird(le4_p, se4_p),
        "pooled_4gene_mut_nonmsk_primary_k3": eng.dersimonian_laird(le4_pnm, se4_pnm),
        "pooled_4gene_mut_incl_smc_tacc_k5": eng.dersimonian_laird(le4_t, se4_t),
        "pooled_4gene_mut_nonmsk_incl_smc_tacc_k4": eng.dersimonian_laird(le4_tnm, se4_tnm),
        "pooled_complete5_all3": eng.dersimonian_laird(le5c_all, se5c_all),
        "pooled_complete5_nonmsk2": eng.dersimonian_laird(le5c_all[1:], se5c_all[1:]),
        "per_cohort_canonical5": canon5_per_cohort,
        "pooled_canonical5_primary_k4": eng.dersimonian_laird(lec5_p, sec5_p),
        "pooled_canonical5_nonmsk_primary_k3": eng.dersimonian_laird(lec5_pnm, sec5_pnm),
    }

    # Receptor discordance sensitivities (primary n_ILC>=10 [k=4] + TACC-SMC [k=5])
    tc_ihc = tc_df[tc_df["ihc_er_her2n"]]
    mbc_noamp = mbc_df[mbc_df["ERBB2_AMP"] == 0]
    fl_tc_ihc = eng.firth_logistic(tc_ihc[["is_ilc", "age_clean"]], tc_ihc["ERBB2_ACT_MUT"].values, "is_ilc")
    fl_mbc_na = eng.firth_logistic(mbc_noamp[["is_ilc", "age_clean"]], mbc_noamp["ERBB2_ACT_MUT"].values, "is_ilc")
    smc_e2_tacc_lor = mr["genomics_by_cohort"]["SMC_Korea"]["events"]["ERBB2_ACT_MUT"]["tacc_log_or"]
    smc_e2_tacc_se = mr["genomics_by_cohort"]["SMC_Korea"]["events"]["ERBB2_ACT_MUT"]["tacc_se"]

    le_na4 = [mr["genomics_by_cohort"][c]["events"]["ERBB2_ACT_MUT"]["log_or"] for c in ["MSK-CHORD", "METABRIC", "TCGA_PanCanAtlas"]] + [fl_mbc_na["log_or"]]
    se_na4 = [mr["genomics_by_cohort"][c]["events"]["ERBB2_ACT_MUT"]["se"] for c in ["MSK-CHORD", "METABRIC", "TCGA_PanCanAtlas"]] + [fl_mbc_na["se"]]
    le_st4 = [mr["genomics_by_cohort"][c]["events"]["ERBB2_ACT_MUT"]["log_or"] for c in ["MSK-CHORD", "METABRIC"]] + [fl_tc_ihc["log_or"], fl_mbc_na["log_or"]]
    se_st4 = [mr["genomics_by_cohort"][c]["events"]["ERBB2_ACT_MUT"]["se"] for c in ["MSK-CHORD", "METABRIC"]] + [fl_tc_ihc["se"], fl_mbc_na["se"]]

    out["receptor_discordance_sensitivity"] = {
        "tcga_seq_ilc_n": int((tc_df["is_ilc"] == 1).sum()),
        "tcga_seq_ilc_pam50_fallback": int(tc_df.loc[tc_df["is_ilc"] == 1, "pam50_fallback"].sum()),
        "tcga_seq_idc_n": int((tc_df["is_ilc"] == 0).sum()),
        "tcga_seq_idc_pam50_fallback": int(tc_df.loc[tc_df["is_ilc"] == 0, "pam50_fallback"].sum()),
        "tcga_ihc_only_n_ilc": int((tc_ihc["is_ilc"] == 1).sum()),
        "tcga_ihc_only_n_idc": int((tc_ihc["is_ilc"] == 0).sum()),
        "mbc_noamp_n_ilc": int((mbc_noamp["is_ilc"] == 1).sum()),
        "mbc_noamp_n_idc": int((mbc_noamp["is_ilc"] == 0).sum()),
        "mbc_noamp_erbb2_aor": round(fl_mbc_na["or"], 3),
        "pooled_erbb2_excl_mbc_amp_primary_k4": eng.dersimonian_laird(le_na4, se_na4),
        "pooled_erbb2_strict_tcga_ihc_and_no_mbc_amp_primary_k4": eng.dersimonian_laird(le_st4, se_st4),
        "pooled_erbb2_excl_mbc_amp_incl_smc_tacc_k5": eng.dersimonian_laird(le_na4 + [smc_e2_tacc_lor], se_na4 + [smc_e2_tacc_se]),
        "pooled_erbb2_strict_tcga_ihc_and_no_mbc_amp_incl_smc_tacc_k5": eng.dersimonian_laird(le_st4 + [smc_e2_tacc_lor], se_st4 + [smc_e2_tacc_se]),
    }

    out_path = RES_DIR / "sensitivity_reconciliation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")
    print("Strict T1/pN0 5-yr ILC:", out["scanb_strata_rfi_cis"]["Size_le20mm_LNneg"]["Pure_ILC"])
    print("No-chemo 5-yr ILC (all-IDC / sub-refit):",
          out["scanb_no_chemo_and_endocrine_only"]["No_Chemotherapy"]["overall_all_idc_model"]["5yr"],
          out["scanb_no_chemo_and_endocrine_only"]["No_Chemotherapy"]["overall_subgroup_refit_idc_model"]["5yr"])
    print("ROR-T1 + LN (All / 2010-2015):",
          out["scanb_ror_t1_sensitivity"]["ROR_T1_plus_LN_All_ILC"]["5yr"],
          out["scanb_ror_t1_sensitivity"]["ROR_T1_plus_LN_2010_2015_ILC"]["5yr"])
    print("Unpenalized 1-df NRI 5yr/8yr:", out["scanb_exact_nri_audit"]["5yr"]["nri_total_complete_case"], out["scanb_exact_nri_audit"]["8yr"]["nri_total_complete_case"])
    print("Canonical 5-gene MSK Met:", out["canonical_actionable_5gene_sensitivity"]["MSK_Metastatic_921"]["COMP5_CANON"])
    print("Harmonized 4-gene primary k4:", out["harmonized_composite_sensitivity"]["pooled_4gene_mut_primary_k4"])


if __name__ == "__main__":
    main()
