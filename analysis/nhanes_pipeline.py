"""
nhanes_pipeline.py  —  UPF-NeuroCog v2.0
==========================================
Builds the NHANES analysis cohort: dietary recall, demographics, body measures,
physical activity, HbA1c and blood pressure, merged on SEQN, with survey weights
carried through, and (optionally) the UPF energy share from NOVA-classified foods.

Cycles
------
  "2019"  NHANES 2017-March 2020 pre-pandemic release (files named P_*.xpt at CDC).
          This is the combined release and ALREADY contains the 2017-2018 participants.
  "2017"  NHANES 2017-2018 only (files named *_J.xpt at CDC).

  Use ONE of them. Stacking "2017" and "2019" would count the 2017-2018 participants
  twice, so the script refuses to do it. Default: "2019" (combined release).

Data source (current CDC location):
  https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/

Usage
-----
  python nhanes_pipeline.py --cycles 2019 --outdir ../data/nhanes
  python nhanes_pipeline.py --cycles 2019 --outdir ../data/nhanes \\
        --nova_csv ../data/nova_classified.csv
  python nhanes_pipeline.py --outdir ../data/nhanes --output ../data/nhanes_processed.parquet

Changes vs previous version
---------------------------
  1. CDC URLs updated; downloads are validated (an HTML page saved as .XPT is detected,
     deleted and re-downloaded instead of crashing later in pyreadstat).
  2. Stacking the J and P cycles is blocked (double counting).
  3. Survey design variables are kept: wt_diet_d1, wt_mec, wt_int, psu, strata.
  4. Cohort restricted to adults (--min_age, default 18) with a complete, reliable
     day-1 recall (DR1DRSTZ == 1) and a positive dietary weight; a flow table is printed.
  5. Binary flags (low_income, obese, hyperglycemia, sodium_high, fiber_low) stay NaN when
     the source value is missing (they used to turn "unknown" into 0).
  6. NHANES "don't know / refused" codes recoded to NaN (education, activity, minutes).
  7. Blood pressure variables fixed for the oscillometric file (BPXOSY1/BPXODI1).
  8. UPF share: vectorised, uses the dietary file of the selected cycle (no hard-coded _J
     path), de-duplicates the NOVA table, and reports the share of energy that is
     unclassified (nova_unclassified_pct).
  9. --output added (.csv or .parquet) so the README-style command works.
 10. PHQ-9 depression screener added (DPQ_J / P_DPQ, adults 18+): phq_tired (DPQ040) and
     phq_concentrate (DPQ070) on a 0-3 scale, plus tired_often, concentration_often and
     fatigue_symptom flags (score >= 2 = more than half the days). Refused / don't-know
     codes become NaN. Item 9 (self-harm) is not loaded.
"""

import argparse
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

# ─────────────────────────────────────────────────────────────
# Dataset manifests
# ─────────────────────────────────────────────────────────────
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"
XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"

# module -> (file name at CDC without extension, local file name)
CYCLES = {
    "2017": {
        "label": "2017-2018",
        "files": {
            "dietary_total":     ("DR1TOT_J", "DR1TOT_J.XPT"),
            "dietary_indiv":     ("DR1IFF_J", "DR1IFF_J.XPT"),
            "demographics":      ("DEMO_J",   "DEMO_J.XPT"),
            "bmi":               ("BMX_J",    "BMX_J.XPT"),
            "physical_activity": ("PAQ_J",    "PAQ_J.XPT"),
            "hba1c":             ("GHB_J",    "GHB_J.XPT"),
            "blood_pressure":    ("BPX_J",    "BPX_J.XPT"),
            "depression":        ("DPQ_J",    "DPQ_J.XPT"),
        },
        "wt_diet": "WTDRD1", "wt_mec": "WTMEC2YR", "wt_int": "WTINT2YR",
        "default_name": "nhanes_2017_2018_merged.csv",
    },
    "2019": {
        "label": "2017-March 2020 (pre-pandemic combined release)",
        "files": {
            "dietary_total":     ("P_DR1TOT", "DR1TOT_P.XPT"),
            "dietary_indiv":     ("P_DR1IFF", "DR1IFF_P.XPT"),
            "demographics":      ("P_DEMO",   "DEMO_P.XPT"),
            "bmi":               ("P_BMX",    "BMX_P.XPT"),
            "physical_activity": ("P_PAQ",    "PAQ_P.XPT"),
            "hba1c":             ("P_GHB",    "GHB_P.XPT"),
            "blood_pressure":    ("P_BPXO",   "BPXO_P.XPT"),
            "depression":        ("P_DPQ",    "DPQ_P.XPT"),
        },
        "wt_diet": "WTDRD1PP", "wt_mec": "WTMECPRP", "wt_int": "WTINTPRP",
        "default_name": "nhanes_2017_2020_merged.csv",
    },
}

DIETARY_VARS = ["SEQN", "DR1DRSTZ", "DR1TKCAL", "DR1TPROT", "DR1TCARB",
                "DR1TSUGR", "DR1TFIBE", "DR1TTFAT", "DR1TSODI"]
DEMO_VARS    = ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3",
                "DMDEDUC2", "INDFMPIR", "SDMVPSU", "SDMVSTRA"]
BMI_VARS     = ["SEQN", "BMXBMI", "BMXWT", "BMXHT"]
PAQ_VARS     = ["SEQN", "PAQ605", "PAQ620", "PAQ650", "PAQ665", "PAD660", "PAD680"]
HBA1C_VARS   = ["SEQN", "LBXGH"]
# 2017-2018 file: BPXSY1/BPXDI1; oscillometric file (2017-Mar 2020): BPXOSY1/BPXODI1
BP_VARS      = ["SEQN", "BPXSY1", "BPXDI1", "BPXOSY1", "BPXODI1"]
# PHQ-9 items used as the fatigue/concentration outcome (adults 18+, past 2 weeks, scored 0-3).
# Item 9 (self-harm) is deliberately NOT loaded.
DPQ_VARS     = ["SEQN", "DPQ040", "DPQ070"]   # DPQ040 tired / little energy; DPQ070 trouble concentrating


# ─────────────────────────────────────────────────────────────
# Download helpers
# ─────────────────────────────────────────────────────────────

def is_valid_xpt(path: Path) -> bool:
    """A real SAS transport file starts with a fixed header; an HTML page does not."""
    try:
        with open(path, "rb") as fh:
            return fh.read(len(XPT_MAGIC)) == XPT_MAGIC
    except OSError:
        return False


def download_xpt(remote_name: str, dest_path: Path) -> Path:
    """Download a CDC NHANES XPT file if not already cached, and validate it."""
    if dest_path.exists():
        if is_valid_xpt(dest_path):
            print(f"  [cache] {dest_path.name}")
            return dest_path
        print(f"  [bad cache] {dest_path.name} is not an XPT file "
              f"(probably an HTML page) -> deleting and re-downloading")
        dest_path.unlink()

    url = f"{BASE_URL}/{remote_name}.xpt"
    print(f"  [download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as out:
        shutil.copyfileobj(resp, out)

    if not is_valid_xpt(dest_path):
        dest_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{url} did not return a valid XPT file (got a web page instead). "
            f"Download it in a browser and save it as {dest_path}."
        )
    return dest_path


def load_xpt(path: Path, keep_cols: list = None) -> pd.DataFrame:
    """Read SAS XPT file; optionally keep only specified columns."""
    df, _ = pyreadstat.read_xport(str(path))
    if keep_cols:
        present = [c for c in keep_cols if c in df.columns]
        df = df[present]
    return df


# ─────────────────────────────────────────────────────────────
# Per-cycle pipeline
# ─────────────────────────────────────────────────────────────

def process_cycle(cycle_key: str, raw_dir: Path) -> pd.DataFrame:
    """Download (if needed) and merge all NHANES modules for one release."""
    cfg = CYCLES[cycle_key]
    cycle_dir = raw_dir / f"nhanes_{cycle_key}"
    cycle_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== NHANES {cfg['label']} ===")

    paths = {}
    for module, (remote, local) in cfg["files"].items():
        paths[module] = download_xpt(remote, cycle_dir / local)

    wt_diet, wt_mec, wt_int = cfg["wt_diet"], cfg["wt_mec"], cfg["wt_int"]

    dietary = load_xpt(paths["dietary_total"],     DIETARY_VARS + [wt_diet])
    demo    = load_xpt(paths["demographics"],      DEMO_VARS + [wt_int, wt_mec])
    bmi     = load_xpt(paths["bmi"],               BMI_VARS)
    paq     = load_xpt(paths["physical_activity"], PAQ_VARS)
    hba1c   = load_xpt(paths["hba1c"],             HBA1C_VARS)
    bp      = load_xpt(paths["blood_pressure"],    BP_VARS)
    dpq     = load_xpt(paths["depression"],        DPQ_VARS)

    for name, d in (("dietary", dietary), ("demographics", demo)):
        for w in (wt_diet, wt_int, wt_mec):
            if name == "dietary" and w != wt_diet:
                continue
            if name == "demographics" and w == wt_diet:
                continue
            if w not in d.columns:
                print(f"  [warn] expected survey weight {w} not found in {name} file")

    df = (dietary
          .merge(demo,  on="SEQN", how="left")
          .merge(bmi,   on="SEQN", how="left")
          .merge(paq,   on="SEQN", how="left")
          .merge(hba1c, on="SEQN", how="left")
          .merge(bp,    on="SEQN", how="left")
          .merge(dpq,   on="SEQN", how="left"))

    df = df.rename(columns={wt_diet: "wt_diet_d1", wt_mec: "wt_mec", wt_int: "wt_int"})
    df["cycle"] = cfg["label"]
    print(f"  Merged n={len(df):,} participants, {df.shape[1]} variables")
    return df


# ─────────────────────────────────────────────────────────────
# NOVA energy share computation
# ─────────────────────────────────────────────────────────────

def compute_upf_energy_share(individual_foods_path: Path,
                             nova_classified_csv: str) -> pd.DataFrame:
    """
    Each participant's UPF energy share (%) from the day-1 individual foods file.

    nova_classified_csv must have columns: DR1IFDCD (food code), nova_group (1-4).
    Foods without a NOVA class count towards the denominator but not the numerator;
    their share is reported as nova_unclassified_pct so coverage can be checked.
    """
    indiv, _ = pyreadstat.read_xport(str(individual_foods_path))
    nova = (pd.read_csv(nova_classified_csv)[["DR1IFDCD", "nova_group"]]
              .drop_duplicates("DR1IFDCD"))

    indiv = indiv[["SEQN", "DR1IFDCD", "DR1IKCAL"]].merge(nova, on="DR1IFDCD", how="left")
    kcal = indiv["DR1IKCAL"].fillna(0.0)
    indiv["kcal"] = kcal
    indiv["upf_kcal"] = kcal.where(indiv["nova_group"] == 4, 0.0)
    indiv["unclassified_kcal"] = kcal.where(indiv["nova_group"].isna(), 0.0)

    per_person = (indiv.groupby("SEQN", as_index=False)[["kcal", "upf_kcal", "unclassified_kcal"]]
                       .sum()
                       .rename(columns={"kcal": "total_kcal_foods"}))
    denom = per_person["total_kcal_foods"].where(per_person["total_kcal_foods"] > 0)
    per_person["upf_energy_pct"] = 100 * per_person["upf_kcal"] / denom
    per_person["nova_unclassified_pct"] = 100 * per_person["unclassified_kcal"] / denom
    return per_person[["SEQN", "upf_energy_pct", "upf_kcal",
                       "total_kcal_foods", "nova_unclassified_pct"]]


# ─────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────
RENAME = {
    "RIDAGEYR": "age", "RIAGENDR": "sex", "RIDRETH3": "race_eth",
    "DMDEDUC2": "education", "INDFMPIR": "poverty_ratio",
    "BMXBMI": "bmi", "BMXWT": "weight_kg", "BMXHT": "height_cm",
    "LBXGH": "hba1c_pct",
    "DR1DRSTZ": "recall_status",
    "DR1TKCAL": "total_energy_kcal", "DR1TSODI": "sodium_mg",
    "DR1TSUGR": "sugar_g", "DR1TPROT": "protein_g",
    "DR1TFIBE": "fiber_g", "DR1TCARB": "carb_g", "DR1TTFAT": "fat_g",
    "PAQ605": "vigorous_activity",       # NHANES item: vigorous WORK activity (1=yes, 2=no)
    "BPXSY1": "sbp", "BPXOSY1": "sbp",   # only one of each pair exists per release
    "BPXDI1": "dbp", "BPXODI1": "dbp",
    "SDMVPSU": "psu", "SDMVSTRA": "strata",
    "DPQ040": "phq_tired", "DPQ070": "phq_concentrate",
}

RACE_MAP = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White",
            4: "NH Black", 6: "NH Asian", 7: "Other/Multiracial"}


def flag(source: pd.Series, condition: pd.Series) -> pd.Series:
    """1.0 / 0.0 flag that stays NaN wherever the source value is missing."""
    return condition.astype(float).where(source.notna())


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create analysis-ready features from raw NHANES variables."""
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})

    # NHANES "don't know / refused" codes -> missing
    if "education" in df:
        df["education"] = df["education"].where(~df["education"].isin([7, 9]))
    for col in ("vigorous_activity", "PAQ620", "PAQ650", "PAQ665"):
        if col in df:
            df[col] = df[col].where(~df[col].isin([7, 9]))
    for col in ("PAD660", "PAD680"):
        if col in df:
            df[col] = df[col].where(~df[col].isin([7777, 9999]))
    for col in ("phq_tired", "phq_concentrate"):          # 0-3; 7 = refused, 9 = don't know
        if col in df:
            df[col] = df[col].where(df[col].between(0, 3))

    # Derived features (missing stays missing)
    df["is_female"]     = flag(df["sex"], df["sex"] == 2)
    df["low_income"]    = flag(df["poverty_ratio"], df["poverty_ratio"] < 1.85)
    df["obese"]         = flag(df["bmi"], df["bmi"] >= 30)
    df["hyperglycemia"] = flag(df["hba1c_pct"], df["hba1c_pct"] >= 5.7)   # HbA1c >= 5.7%
    df["sodium_high"]   = flag(df["sodium_mg"], df["sodium_mg"] > 2300)
    df["fiber_low"]     = flag(df["fiber_g"], df["fiber_g"] < 25)
    df["race_eth_label"] = df["race_eth"].map(RACE_MAP)

    # Outcome flags: 2 = "more than half the days", 3 = "nearly every day" in the past 2 weeks
    if {"phq_tired", "phq_concentrate"} <= set(df.columns):
        tired, conc = df["phq_tired"], df["phq_concentrate"]
        df["tired_often"] = flag(tired, tired >= 2)
        df["concentration_often"] = flag(conc, conc >= 2)
        any_high = (tired >= 2) | (conc >= 2)
        both_observed = tired.notna() & conc.notna()
        # 1 if either symptom is frequent; 0 only if both were answered and neither is frequent
        df["fatigue_symptom"] = any_high.astype(float).where(any_high | both_observed)
    df["age_group"] = pd.cut(
        df["age"], bins=[17, 34, 49, 64, 120],
        labels=["18-34", "35-49", "50-64", "65+"]
    )
    return df


def apply_cohort_filters(df: pd.DataFrame, min_age: int) -> pd.DataFrame:
    """Adults with a complete, reliable day-1 dietary recall and a positive weight."""
    print("\nCohort flow:")
    print(f"  Dietary day-1 file participants : {len(df):,}")
    df = df[df["age"] >= min_age]
    print(f"  Age >= {min_age:<3}                     : {len(df):,}")
    if "recall_status" in df:
        df = df[df["recall_status"] == 1]
        print(f"  Reliable day-1 recall (status 1): {len(df):,}")
    else:
        print("  [warn] DR1DRSTZ not found -> recall-status filter skipped")
    if "wt_diet_d1" in df:
        df = df[df["wt_diet_d1"] > 0]
        print(f"  Dietary weight > 0              : {len(df):,}")
    else:
        print("  [warn] dietary weight not found -> weight filter skipped")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="NHANES 2017-2020 Pipeline — UPF-NeuroCog v2.0")
    parser.add_argument("--outdir", default="data/nhanes",
                        help="Directory for raw XPT files and the default output")
    parser.add_argument("--cycles", nargs="+", default=["2019"], choices=["2017", "2019"],
                        help="'2019' = combined 2017-March 2020 release (default); "
                             "'2017' = 2017-2018 only. Use one, not both.")
    parser.add_argument("--nova_csv", default=None,
                        help="NOVA CSV (DR1IFDCD, nova_group) to add UPF energy share")
    parser.add_argument("--output", default=None,
                        help="Output path (.csv or .parquet); default <outdir>/<cycle file name>")
    parser.add_argument("--min_age", type=int, default=18, help="Minimum age in years (default 18)")
    args = parser.parse_args()

    if len(set(args.cycles)) > 1:
        parser.error("2017 and 2019 overlap (the 2019 release contains the 2017-2018 "
                     "participants). Choose one cycle.")
    cycle = args.cycles[0]

    raw_dir = Path(args.outdir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    df = process_cycle(cycle, raw_dir)
    df = engineer_features(df)
    df = apply_cohort_filters(df, args.min_age)

    if args.nova_csv:
        indiv_path = raw_dir / f"nhanes_{cycle}" / CYCLES[cycle]["files"]["dietary_indiv"][1]
        upf = compute_upf_energy_share(indiv_path, args.nova_csv)
        df = df.merge(upf, on="SEQN", how="left")
        print(f"\nUPF energy share (%), unweighted:\n{df['upf_energy_pct'].describe().round(2)}")
        print(f"Mean unclassified energy share: {df['nova_unclassified_pct'].mean():.1f}%")

    out_path = Path(args.output) if args.output else raw_dir / CYCLES[cycle]["default_name"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".parquet":
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)

    print(f"\n[nhanes_pipeline] Saved -> {out_path}")
    print(f"  Participants : {len(df):,}")
    print(f"  Variables    : {df.shape[1]}")
    if "wt_diet_d1" in df:
        print("  Outcome availability (weighted prevalence uses the dietary day-1 weight):")
        for c in ("tired_often", "concentration_often", "fatigue_symptom"):
            if c in df:
                m = df[c].notna()
                if m.any():
                    prev = np.average(df.loc[m, c], weights=df.loc[m, "wt_diet_d1"])
                    print(f"    {c:<20} observed {m.sum():>6,}   weighted prevalence {100 * prev:5.1f}%")
    miss = df.isna().mean().sort_values(ascending=False)
    print("  Highest missingness:")
    print(miss.head(8).round(3).to_string())


if __name__ == "__main__":
    main()