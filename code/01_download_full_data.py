#!/usr/bin/env python3
"""
Stage 1 (Step-0) Official Open Public Data Acquisition & SHA-256 Freezing Script
for Invasive Lobular (ILC) vs Invasive Ductal (IDC) Breast Carcinoma Multi-Cohort Study.

Data Governance:
  - 100% Instant-Open official public endpoints ( ESM / Mendeley v4,
    cBioPortal GitHub Datahub & cBioPortal public REST API).
  - Strictly ONE MSK cohort (`msk_chord_2024`, filtered to Breast Cancer); ZERO
    additional MSK cohorts; non-MSK external cohorts (`brca_metabric`,
    `brca_tcga_pan_can_atlas_2018`, `brca_tcga_pub2015`, `brca_mbcproject_2022`,
    `brca_aurora_2023`, `brca_igr_2015`, `brca_smc_2018`).
  - Zero fabricated/synthetic data. All artifacts checksummed via SHA-256.
"""
import argparse
import gzip
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "raw_data"
VER_DIR = BASE_DIR / "environment"
RES_DIR = BASE_DIR / "results"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (ClinicalGenomicsAudit/1.0)"})

# Core actionable, ILC-defining, endocrine-resistance & breast cancer driver panel (42 genes)
BREAST_DRIVER_GENES = [
    "CDH1", "PIK3CA", "ERBB2", "TP53", "GATA3", "FOXA1", "TBX3", "PTEN",
    "AKT1", "ESR1", "NF1", "RB1", "MAP3K1", "MAP2K4", "RUNX1", "CBFB",
    "BRCA1", "BRCA2", "PALB2", "ARID1A", "KMT2C", "KRAS", "BRAF", "FGFR1",
    "CCND1", "MYC", "MDM2", "ERBB3", "PIK3R1", "NCOR1", "ATM", "CHEK2",
    "SPEN", "FAT1", "MTOR", "TSC1", "TSC2", "CDKN2A", "NOTCH1", "EGFR",
    "SF3B1", "CTCF",
]

# Oncotype DX 16 cancer genes + 5 reference genes (21-gene recurrence proxy) + PAM50 key proliferation/ER/HER2 genes
MRNA_PANEL_GENES = sorted(list(set([
    # 21-gene proxy
    "ESR1", "PGR", "BCL2", "SCUBE2",
    "ERBB2", "GRB7",
    "MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2",
    "MMP11", "CTSV", "GSTM1", "CD68", "BAG1",
    "ACTB", "GAPDH", "RPLP0", "GUS", "GUSB", "TFRC",
    # Extra PAM50 / ILC markers
    "CDH1", "FOXA1", "GATA3", "KRT5", "KRT14", "KRT17", "EGFR", "FOXC1",
    "CCNE1", "CDC20", "CEP55", "MELK", "NDC80", "NUF2", "PTTG1", "RRM2",
    "TYMS", "UBE2C", "UBE2T", "MLPH", "NAT1", "SLC39A6", "MAPT", "PGR",
])))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_with_retry(method: str, url: str, retries: int = 4, timeout: int = 120, **kwargs):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = SESSION.request(method, url, timeout=timeout, **kwargs)
            if r.status_code == 200:
                return r
            last_err = RuntimeError(f"HTTP {r.status_code} for {url}: {r.text[:200]}")
        except Exception as exc:
            last_err = exc
        time.sleep(1.5 * attempt)
    raise last_err


def download_binary(url: str, dest: Path, force: bool = False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100 and not force:
        return
    r = fetch_with_retry("GET", url, timeout=180)
    dest.write_bytes(r.content)


def get_entrez_map(symbols: list[str]) -> dict[str, int]:
    r = fetch_with_retry(
        "POST",
        "https://www.cbioportal.org/api/genes/fetch?geneIdType=HUGO_GENE_SYMBOL",
        json=symbols,
        timeout=60,
    )
    out = {}
    for g in r.json():
        out[g["hugoGeneSymbol"]] = int(g["entrezGeneId"])
    return out


def get_study_samples(study_id: str) -> list[dict]:
    r = fetch_with_retry(
        "GET",
        f"https://www.cbioportal.org/api/studies/{study_id}/samples?pageSize=100000",
        timeout=90,
    )
    return r.json()


def fetch_mutations_to_tsv(
    profile_id: str,
    sample_ids: list[str],
    entrez_ids: list[int],
    dest: Path,
    force: bool = False,
):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 20 and not force:
        return
    rows = []
    # Batch sample IDs in chunks of 1500 to avoid API payload limits
    chunk_size = 1500
    for i in range(0, len(sample_ids), chunk_size):
        chunk = sample_ids[i : i + chunk_size]
        r = fetch_with_retry(
            "POST",
            f"https://www.cbioportal.org/api/molecular-profiles/{profile_id}/mutations/fetch?projection=DETAILED",
            json={"sampleIds": chunk, "entrezGeneIds": entrez_ids},
            timeout=120,
        )
        for m in r.json():
            rows.append(
                {
                    "patientId": m.get("patientId", ""),
                    "sampleId": m.get("sampleId", ""),
                    "hugoGeneSymbol": m.get("gene", {}).get("hugoGeneSymbol", ""),
                    "entrezGeneId": m.get("entrezGeneId", ""),
                    "proteinChange": m.get("proteinChange", ""),
                    "mutationType": m.get("mutationType", ""),
                    "variantType": m.get("variantType", ""),
                    "functionalImpactScore": m.get("functionalImpactScore", ""),
                    "mutationStatus": m.get("mutationStatus", ""),
                    "tumorAltCount": m.get("tumorAltCount", ""),
                    "tumorRefCount": m.get("tumorRefCount", ""),
                    "proteinPosStart": m.get("proteinPosStart", ""),
                    "proteinPosEnd": m.get("proteinPosEnd", ""),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(
            columns=[
                "patientId", "sampleId", "hugoGeneSymbol", "entrezGeneId",
                "proteinChange", "mutationType", "variantType",
                "functionalImpactScore", "mutationStatus",
                "tumorAltCount", "tumorRefCount", "proteinPosStart", "proteinPosEnd",
            ]
        )
    df.to_csv(dest, sep="\t", index=False)


def fetch_molecular_data_to_tsv(
    profile_id: str,
    sample_ids: list[str],
    entrez_ids: list[int],
    dest: Path,
    force: bool = False,
):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 20 and not force:
        return
    rows = []
    chunk_size = 1500
    for i in range(0, len(sample_ids), chunk_size):
        chunk = sample_ids[i : i + chunk_size]
        r = fetch_with_retry(
            "POST",
            f"https://www.cbioportal.org/api/molecular-profiles/{profile_id}/molecular-data/fetch?projection=DETAILED",
            json={"sampleIds": chunk, "entrezGeneIds": entrez_ids},
            timeout=120,
        )
        for rec in r.json():
            rows.append(
                {
                    "patientId": rec.get("patientId", ""),
                    "sampleId": rec.get("sampleId", ""),
                    "hugoGeneSymbol": rec.get("gene", {}).get("hugoGeneSymbol", ""),
                    "entrezGeneId": rec.get("entrezGeneId", ""),
                    "value": rec.get("value", ""),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["patientId", "sampleId", "hugoGeneSymbol", "entrezGeneId", "value"])
    df.to_csv(dest, sep="\t", index=False)


def fetch_clinical_api_fallback(study_id: str, dtype: str, dest: Path):
    """Fallback if datahub text file isn't available."""
    r = fetch_with_retry(
        "GET",
        f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType={dtype}&pageSize=500000",
        timeout=120,
    )
    recs = r.json()
    key = "patientId" if dtype == "PATIENT" else "sampleId"
    rows = {}
    for rec in recs:
        k = rec[key]
        if k not in rows:
            rows[k] = {"PATIENT_ID": rec["patientId"]}
            if dtype == "SAMPLE":
                rows[k]["SAMPLE_ID"] = rec["sampleId"]
        rows[k][rec["clinicalAttributeId"]] = rec["value"]
    df = pd.DataFrame(list(rows.values()))
    df.to_csv(dest, sep="\t", index=False)


def download_cbioportal_clinical(study_id: str, rel_prefix: Path, force: bool = False):
    """Download data_clinical_patient.txt and data_clinical_sample.txt from cBioPortal datahub (or REST API fallback)."""
    urls = {}
    for kind, fname in [("PATIENT", "data_clinical_patient.txt"), ("SAMPLE", "data_clinical_sample.txt")]:
        dest = RAW_DIR / f"{rel_prefix}_{kind.lower()}.tsv"
        url = f"https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/{study_id}/{fname}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not (dest.exists() and dest.stat().st_size > 100 and not force):
            try:
                r = fetch_with_retry("GET", url, retries=2, timeout=90)
                dest.write_bytes(r.content)
            except Exception:
                url = f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType={kind}"
                fetch_clinical_api_fallback(study_id, kind, dest)
        urls[kind] = (dest, url)
    return urls


def filter_msk_chord_to_breast(force: bool = False) -> tuple[list[str], list[str], list[dict]]:
    """Download official MSK-CHORD 2024 clinical & timeline files and filter cleanly to Breast Cancer."""
    manifest_entries = []
    base_url = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/msk_chord_2024"
    pt_dest = RAW_DIR / "primary/msk_chord_2024_breast_clinical_patient.tsv"
    sp_dest = RAW_DIR / "primary/msk_chord_2024_breast_clinical_sample.tsv"
    ts_dest = RAW_DIR / "primary/msk_chord_2024_breast_timeline_tumor_sites.tsv.gz"
    tx_dest = RAW_DIR / "primary/msk_chord_2024_breast_timeline_treatment.tsv.gz"
    dx_dest = RAW_DIR / "primary/msk_chord_2024_breast_timeline_diagnosis.tsv.gz"
    pr_dest = RAW_DIR / "primary/msk_chord_2024_breast_timeline_progression.tsv.gz"
    sp_tl_dest = RAW_DIR / "primary/msk_chord_2024_breast_timeline_specimen.tsv.gz"

    if not (pt_dest.exists() and sp_dest.exists() and not force):
        print("[DOWNLOAD] Fetching MSK-CHORD 2024 clinical sample & filtering strictly to Breast Cancer...")
        r_sp = fetch_with_retry("GET", f"{base_url}/data_clinical_sample.txt", timeout=180)
        sp_all = pd.read_csv(io.StringIO(r_sp.text), sep="\t", comment="#", low_memory=False)
        sp_bc = sp_all[sp_all["CANCER_TYPE"].astype(str).str.contains("Breast", case=False, na=False)].copy()
        bc_pids_set = set(sp_bc["PATIENT_ID"].astype(str))
        sp_dest.parent.mkdir(parents=True, exist_ok=True)
        sp_bc.to_csv(sp_dest, sep="\t", index=False)

        print(f"  MSK-CHORD Breast samples: {len(sp_bc)}, unique patients: {len(bc_pids_set)}")
        r_pt = fetch_with_retry("GET", f"{base_url}/data_clinical_patient.txt", timeout=180)
        pt_all = pd.read_csv(io.StringIO(r_pt.text), sep="\t", comment="#", low_memory=False)
        pt_bc = pt_all[pt_all["PATIENT_ID"].astype(str).isin(bc_pids_set)].copy()
        pt_bc.to_csv(pt_dest, sep="\t", index=False)

    sp_bc = pd.read_csv(sp_dest, sep="\t", low_memory=False)
    bc_pids_set = set(sp_bc["PATIENT_ID"].astype(str))
    for fname, dest in [
        ("data_timeline_tumor_sites.txt", ts_dest),
        ("data_timeline_treatment.txt", tx_dest),
        ("data_timeline_diagnosis.txt", dx_dest),
        ("data_timeline_progression.txt", pr_dest),
        ("data_timeline_specimen.txt", sp_tl_dest),
    ]:
        if dest.exists() and dest.stat().st_size > 20 and not force:
            continue
        print(f"[DOWNLOAD] Fetching MSK-CHORD {fname} & filtering to Breast Cancer...")
        r_tl = fetch_with_retry("GET", f"{base_url}/{fname}", timeout=240)
        lines = r_tl.text.splitlines()
        header = lines[0]
        out_lines = [header]
        for ln in lines[1:]:
            pid = ln.split("\t", 1)[0]
            if pid in bc_pids_set:
                out_lines.append(ln)
        with gzip.open(dest, "wt", encoding="utf-8") as gz:
            gz.write("\n".join(out_lines) + "\n")

    bc_sids = sp_bc["SAMPLE_ID"].astype(str).unique().tolist()
    bc_pids = sp_bc["PATIENT_ID"].astype(str).unique().tolist()

    for dest, fname, note in [
        (pt_dest, "data_clinical_patient.txt", f"MSK-CHORD 2024 Breast Cancer patients (N={len(bc_pids)}; SOLE MSK cohort)"),
        (sp_dest, "data_clinical_sample.txt", f"MSK-CHORD 2024 Breast Cancer samples (N={len(bc_sids)}; SOLE MSK cohort)"),
        (ts_dest, "data_timeline_tumor_sites.txt", "MSK-CHORD 2024 Breast Cancer longitudinal NLP metastatic tumor sites timeline"),
        (tx_dest, "data_timeline_treatment.txt", "MSK-CHORD 2024 Breast Cancer longitudinal systemic therapy timeline"),
        (dx_dest, "data_timeline_diagnosis.txt", "MSK-CHORD 2024 Breast Cancer diagnosis timeline (for exact left-truncation entry time)"),
        (pr_dest, "data_timeline_progression.txt", "MSK-CHORD 2024 Breast Cancer longitudinal NLP progression timeline"),
        (sp_tl_dest, "data_timeline_specimen.txt", "MSK-CHORD 2024 Breast Cancer sequencing specimen timeline"),
    ]:
        manifest_entries.append((dest, f"{base_url}/{fname}", "primary", note))
    return bc_pids, bc_sids, manifest_entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.verify_only:
        mf = json.loads((RAW_DIR / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
        ok = True
        for f in mf["files"]:
            p = RAW_DIR / f["relative_path"]
            if not p.exists():
                print(f"[FAIL] Missing: {p}")
                ok = False
                continue
            h = sha256_file(p)
            if h != f["sha256"]:
                print(f"[FAIL] SHA mismatch: {p}")
                ok = False
            else:
                print(f"[PASS] {f['relative_path']} ({p.stat().st_size:,} B)")
        sys.exit(0 if ok else 1)

    manifest_items = []  # (Path, url, role, note)

    # 1. SCAN-B v4 (Staaf et al. 2022 + Mendeley yzxtxn4nmd/4 metadata)
    print("[1/9] Downloading SCAN-B v4 (Staaf 2022 ESM + Mendeley v4 metadata)...")
    scanb_xlsx = RAW_DIR / "primary/scanb_staaf2022_clinical_MOESM2_ESM.xlsx"
    scanb_url = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41523-022-00465-3/MediaObjects/41523_2022_465_MOESM2_ESM.xlsx"
    download_binary(scanb_url, scanb_xlsx, args.force)
    manifest_items.append((scanb_xlsx, scanb_url, "primary", "SCAN-B v4 9,206 early breast cancer clinical + histology + PAM50/ROR + OS/RFI/DRFI"))

    mend_json = RAW_DIR / "primary/mendeley_yzxtxn4nmd_v4_metadata.json"
    mend_url = "https://data.mendeley.com/public-api/datasets/yzxtxn4nmd?version=4"
    download_binary(mend_url, mend_json, args.force)
    manifest_items.append((mend_json, mend_url, "primary", "Mendeley Data v4 DOI 10.17632/yzxtxn4nmd.4 metadata"))

    # Resolve Entrez IDs once
    print("[GENES] Resolving Entrez IDs via cBioPortal API...")
    driver_map = get_entrez_map(BREAST_DRIVER_GENES)
    mrna_map = get_entrez_map(MRNA_PANEL_GENES)
    driver_ids = sorted(set(driver_map.values()))
    mrna_ids = sorted(set(mrna_map.values()))
    cdh1_id = [driver_map["CDH1"]]
    print(f"  Drivers mapped: {len(driver_map)}/{len(BREAST_DRIVER_GENES)}; mRNA panel mapped: {len(mrna_map)}/{len(MRNA_PANEL_GENES)}")

    # 2. METABRIC (Primary 15-yr non-MSK discovery/calibration)
    print("[2/9] Downloading METABRIC clinical, mutations, CNA, and 21-gene/PAM50 mRNA...")
    u_meta = download_cbioportal_clinical("brca_metabric", Path("primary/brca_metabric_clinical"), args.force)
    manifest_items.append((u_meta["PATIENT"][0], u_meta["PATIENT"][1], "primary", "METABRIC 2,509 UK/Canada patient clinical & 15-20 yr survival"))
    manifest_items.append((u_meta["SAMPLE"][0], u_meta["SAMPLE"][1], "primary", "METABRIC 2,509 UK/Canada sample histology & ER/HER2/grade"))
    meta_sids = [s["sampleId"] for s in get_study_samples("brca_metabric")]
    meta_mut = RAW_DIR / "primary/brca_metabric_mutations_42genes.tsv"
    fetch_mutations_to_tsv("brca_metabric_mutations", meta_sids, driver_ids, meta_mut, args.force)
    manifest_items.append((meta_mut, "https://www.cbioportal.org/api/molecular-profiles/brca_metabric_mutations/mutations/fetch", "primary", "METABRIC targeted somatic mutations (42 breast driver/actionable genes)"))
    meta_cna = RAW_DIR / "primary/brca_metabric_cna_42genes.tsv"
    fetch_molecular_data_to_tsv("brca_metabric_cna", meta_sids, driver_ids, meta_cna, args.force)
    manifest_items.append((meta_cna, "https://www.cbioportal.org/api/molecular-profiles/brca_metabric_cna/molecular-data/fetch", "primary", "METABRIC CNA calls (42 breast driver/actionable genes)"))
    meta_mrna = RAW_DIR / "primary/brca_metabric_mrna_panel.tsv"
    fetch_molecular_data_to_tsv("brca_metabric_mrna", meta_sids, mrna_ids, meta_mrna, args.force)
    manifest_items.append((meta_mrna, "https://www.cbioportal.org/api/molecular-profiles/brca_metabric_mrna/molecular-data/fetch", "primary", "METABRIC mRNA panel (21-gene proxy + PAM50/CDH1)"))

    # 3. MSK-CHORD 2024 (SOLE MSK cohort — Breast Cancer only)
    print("[3/9] Downloading MSK-CHORD 2024 Breast Cancer clinical, timelines, mutations & CNA...")
    _, msk_sids, msk_entries = filter_msk_chord_to_breast(args.force)
    manifest_items.extend(msk_entries)
    msk_mut = RAW_DIR / "primary/msk_chord_2024_breast_mutations_42genes.tsv"
    fetch_mutations_to_tsv("msk_chord_2024_mutations", msk_sids, driver_ids, msk_mut, args.force)
    manifest_items.append((msk_mut, "https://www.cbioportal.org/api/molecular-profiles/msk_chord_2024_mutations/mutations/fetch", "primary", "MSK-CHORD 2024 Breast Cancer somatic mutations (42 driver/actionable genes)"))
    msk_cna = RAW_DIR / "primary/msk_chord_2024_breast_cna_42genes.tsv"
    fetch_molecular_data_to_tsv("msk_chord_2024_cna", msk_sids, driver_ids, msk_cna, args.force)
    manifest_items.append((msk_cna, "https://www.cbioportal.org/api/molecular-profiles/msk_chord_2024_cna/molecular-data/fetch", "primary", "MSK-CHORD 2024 Breast Cancer CNA calls (42 driver/actionable genes)"))

    # 4. TCGA-BRCA PanCanAtlas 2018 (Non-MSK validation + RPPA E-cadherin + mRNA)
    print("[4/9] Downloading TCGA-BRCA PanCanAtlas 2018 clinical, mutations, GISTIC CNA, RPPA E-cadherin & mRNA...")
    u_tcga = download_cbioportal_clinical("brca_tcga_pan_can_atlas_2018", Path("validation/brca_tcga_pan_can_atlas_2018_clinical"), args.force)
    manifest_items.append((u_tcga["PATIENT"][0], u_tcga["PATIENT"][1], "validation", "TCGA-BRCA PanCanAtlas 1,084 US non-MSK patient clinical & survival"))
    manifest_items.append((u_tcga["SAMPLE"][0], u_tcga["SAMPLE"][1], "validation", "TCGA-BRCA PanCanAtlas 1,084 US non-MSK sample histology & pathology"))
    tcga_sids = [s["sampleId"] for s in get_study_samples("brca_tcga_pan_can_atlas_2018")]
    tcga_mut = RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_mutations_42genes.tsv"
    fetch_mutations_to_tsv("brca_tcga_pan_can_atlas_2018_mutations", tcga_sids, driver_ids, tcga_mut, args.force)
    manifest_items.append((tcga_mut, "https://www.cbioportal.org/api/molecular-profiles/brca_tcga_pan_can_atlas_2018_mutations/mutations/fetch", "validation", "TCGA-BRCA PanCanAtlas somatic mutations (42 genes)"))
    tcga_cna = RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_gistic_42genes.tsv"
    fetch_molecular_data_to_tsv("brca_tcga_pan_can_atlas_2018_gistic", tcga_sids, driver_ids, tcga_cna, args.force)
    manifest_items.append((tcga_cna, "https://www.cbioportal.org/api/molecular-profiles/brca_tcga_pan_can_atlas_2018_gistic/molecular-data/fetch", "validation", "TCGA-BRCA PanCanAtlas GISTIC CNA (42 genes)"))
    # RPPA E-cadherin (CDH1) + ERBB2/ESR1/PGR/PTEN/AKT1 protein verification
    tcga_rppa = RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_rppa_ecad.tsv"
    rppa_url = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/brca_tcga_pan_can_atlas_2018/data_rppa.txt"
    if not (tcga_rppa.exists() and tcga_rppa.stat().st_size > 100 and not args.force):
        r_rppa = fetch_with_retry("GET", rppa_url, timeout=120)
        lines = r_rppa.text.splitlines()
        keep = [lines[0]]
        for ln in lines[1:]:
            key = ln.split("\t", 1)[0].upper()
            if any(k in key for k in ("CDH1", "E-CADHERIN", "ECADHERIN", "ERBB2", "HER2", "ESR1", "ER-ALPHA", "PGR", "PR|", "PTEN", "AKT", "GATA3", "FOXA1", "CTNNB1")):
                keep.append(ln)
        tcga_rppa.write_text("\n".join(keep) + "\n", encoding="utf-8")
    manifest_items.append((tcga_rppa, rppa_url, "validation", "TCGA-BRCA PanCanAtlas RPPA quantitative E-cadherin/HER2/ER/PTEN/AKT protein levels"))
    tcga_mrna = RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_mrna_panel.tsv"
    fetch_molecular_data_to_tsv("brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", tcga_sids, mrna_ids, tcga_mrna, args.force)
    manifest_items.append((tcga_mrna, "https://www.cbioportal.org/api/molecular-profiles/brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna/molecular-data/fetch", "validation", "TCGA-BRCA PanCanAtlas RNA-seq v2 mRNA panel (21-gene proxy + PAM50/CDH1)"))

    # 5. TCGA 2015 Centralized Pathology ILC Special Portrait (brca_tcga_pub2015)
    print("[5/9] Downloading TCGA 2015 Centralized Pathology ILC Reference (brca_tcga_pub2015)...")
    u_t15 = download_cbioportal_clinical("brca_tcga_pub2015", Path("validation/brca_tcga_pub2015_clinical"), args.force)
    manifest_items.append((u_t15["PATIENT"][0], u_t15["PATIENT"][1], "validation", "TCGA Cell 2015 centralized pathology-adjudicated ILC vs IDC patient reference"))
    manifest_items.append((u_t15["SAMPLE"][0], u_t15["SAMPLE"][1], "validation", "TCGA Cell 2015 centralized pathology-adjudicated ILC vs IDC sample reference"))
    t15_sids = [s["sampleId"] for s in get_study_samples("brca_tcga_pub2015")]
    t15_mut = RAW_DIR / "validation/brca_tcga_pub2015_mutations_42genes.tsv"
    fetch_mutations_to_tsv("brca_tcga_pub2015_mutations", t15_sids, driver_ids, t15_mut, args.force)
    manifest_items.append((t15_mut, "https://www.cbioportal.org/api/molecular-profiles/brca_tcga_pub2015_mutations/mutations/fetch", "validation", "TCGA Cell 2015 somatic mutations (42 genes)"))

    # 6. Broad MBCProject 2022 (100% Non-MSK metastatic replication)
    print("[6/9] Downloading Broad MBCProject 2022 (brca_mbcproject_2022)...")
    u_mbc = download_cbioportal_clinical("brca_mbcproject_2022", Path("validation/brca_mbcproject_2022_clinical"), args.force)
    manifest_items.append((u_mbc["PATIENT"][0], u_mbc["PATIENT"][1], "validation", "Broad MBCProject 2022 non-MSK US metastatic breast cancer patients (ascites/ovary/bone/liver/lung/brain)"))
    manifest_items.append((u_mbc["SAMPLE"][0], u_mbc["SAMPLE"][1], "validation", "Broad MBCProject 2022 non-MSK US metastatic breast cancer samples (BX_HISTOLOGY)"))
    mbc_sids = [s["sampleId"] for s in get_study_samples("brca_mbcproject_2022")]
    mbc_mut = RAW_DIR / "validation/brca_mbcproject_2022_mutations_42genes.tsv"
    fetch_mutations_to_tsv("brca_mbcproject_2022_mutations", mbc_sids, driver_ids, mbc_mut, args.force)
    manifest_items.append((mbc_mut, "https://www.cbioportal.org/api/molecular-profiles/brca_mbcproject_2022_mutations/mutations/fetch", "validation", "Broad MBCProject 2022 somatic mutations (42 genes)"))
    mbc_cna = RAW_DIR / "validation/brca_mbcproject_2022_gistic_42genes.tsv"
    fetch_molecular_data_to_tsv("brca_mbcproject_2022_gistic", mbc_sids, driver_ids, mbc_cna, args.force)
    manifest_items.append((mbc_cna, "https://www.cbioportal.org/api/molecular-profiles/brca_mbcproject_2022_gistic/molecular-data/fetch", "validation", "Broad MBCProject 2022 GISTIC CNA (42 genes)"))

    # 7. AURORA US 2023 (100% Non-MSK paired primary-metastatic)
    print("[7/9] Downloading AURORA US 2023 (brca_aurora_2023)...")
    u_aur = download_cbioportal_clinical("brca_aurora_2023", Path("validation/brca_aurora_2023_clinical"), args.force)
    manifest_items.append((u_aur["PATIENT"][0], u_aur["PATIENT"][1], "validation", "AURORA US 2023 non-MSK paired primary-metastatic patients"))
    manifest_items.append((u_aur["SAMPLE"][0], u_aur["SAMPLE"][1], "validation", "AURORA US 2023 non-MSK paired primary-metastatic samples & organ sites"))
    aur_sids = [s["sampleId"] for s in get_study_samples("brca_aurora_2023")]
    aur_mut = RAW_DIR / "validation/brca_aurora_2023_mutations_42genes.tsv"
    fetch_mutations_to_tsv("brca_aurora_2023_mutations", aur_sids, driver_ids, aur_mut, args.force)
    manifest_items.append((aur_mut, "https://www.cbioportal.org/api/molecular-profiles/brca_aurora_2023_mutations/mutations/fetch", "validation", "AURORA US 2023 somatic mutations (42 genes)"))

    # 8. Gustave Roussy France (brca_igr_2015 — 100% Non-MSK French metastatic)
    print("[8/9] Downloading Gustave Roussy France (brca_igr_2015)...")
    u_igr = download_cbioportal_clinical("brca_igr_2015", Path("validation/brca_igr_2015_clinical"), args.force)
    manifest_items.append((u_igr["PATIENT"][0], u_igr["PATIENT"][1], "validation", "Gustave Roussy France 2015 non-MSK metastatic patients"))
    manifest_items.append((u_igr["SAMPLE"][0], u_igr["SAMPLE"][1], "validation", "Gustave Roussy France 2015 non-MSK metastatic samples"))
    igr_sids = [s["sampleId"] for s in get_study_samples("brca_igr_2015")]
    igr_mut = RAW_DIR / "validation/brca_igr_2015_mutations_42genes.tsv"
    fetch_mutations_to_tsv("brca_igr_2015_mutations", igr_sids, driver_ids, igr_mut, args.force)
    manifest_items.append((igr_mut, "https://www.cbioportal.org/api/molecular-profiles/brca_igr_2015_mutations/mutations/fetch", "validation", "Gustave Roussy France 2015 somatic mutations (42 genes)"))
    igr_cna = RAW_DIR / "validation/brca_igr_2015_cna_42genes.tsv"
    fetch_molecular_data_to_tsv("brca_igr_2015_cna", igr_sids, driver_ids, igr_cna, args.force)
    manifest_items.append((igr_cna, "https://www.cbioportal.org/api/molecular-profiles/brca_igr_2015_cna/molecular-data/fetch", "validation", "Gustave Roussy France 2015 CNA calls (42 genes)"))

    # 9. Korean SMC 2018 (brca_smc_2018 — 100% Non-MSK East Asian cohort)
    print("[9/9] Downloading Korean SMC 2018 (brca_smc_2018)...")
    u_smc = download_cbioportal_clinical("brca_smc_2018", Path("validation/brca_smc_2018_clinical"), args.force)
    manifest_items.append((u_smc["PATIENT"][0], u_smc["PATIENT"][1], "validation", "Korean SMC 2018 non-MSK East Asian breast cancer patients"))
    manifest_items.append((u_smc["SAMPLE"][0], u_smc["SAMPLE"][1], "validation", "Korean SMC 2018 non-MSK East Asian breast cancer samples"))
    smc_sids = [s["sampleId"] for s in get_study_samples("brca_smc_2018")]
    smc_mut = RAW_DIR / "validation/brca_smc_2018_mutations_42genes.tsv"
    fetch_mutations_to_tsv("brca_smc_2018_mutations", smc_sids, driver_ids, smc_mut, args.force)
    manifest_items.append((smc_mut, "https://www.cbioportal.org/api/molecular-profiles/brca_smc_2018_mutations/mutations/fetch", "validation", "Korean SMC 2018 somatic mutations (42 genes)"))

    # Freeze DATA_MANIFEST.json, SHA256SUMS.txt, and raw_data_sha256.json
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    files_meta = []
    sha_lines = []
    total_bytes = 0
    for dest, url, role, note in manifest_items:
        rel = str(dest.relative_to(RAW_DIR))
        b = dest.stat().st_size
        h = sha256_file(dest)
        total_bytes += b
        files_meta.append(
            {
                "relative_path": rel,
                "source_url": url,
                "downloaded_at_utc": now_utc,
                "bytes": b,
                "sha256": h,
                "role": role,
                "records_note": note,
            }
        )
        sha_lines.append(f"{h}  {rel}")

    manifest = {
        "study_id": "breast-ilc-idc-organotropism-genomic-calibration",
        "generated_at_utc": now_utc,
        "sole_msk_cohort": "msk_chord_2024",
        "non_msk_external_cohorts": [
            "SCAN-B v4 (yzxtxn4nmd/4)",
            "brca_metabric",
            "brca_tcga_pan_can_atlas_2018",
            "brca_tcga_pub2015",
            "brca_mbcproject_2022",
            "brca_aurora_2023",
            "brca_igr_2015",
            "brca_smc_2018",
        ],
        "total_files": len(files_meta),
        "total_bytes": total_bytes,
        "files": files_meta,
    }
    (RAW_DIR / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    VER_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    (VER_DIR / "raw_data_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (RES_DIR / "raw_data_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"[DONE] Downloaded & SHA-256 frozen {len(files_meta)} files ({total_bytes/1e6:.2f} MB)")
    print("=" * 72)


if __name__ == "__main__":
    main()
