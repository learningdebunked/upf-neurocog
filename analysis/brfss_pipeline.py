"""
brfss_pipeline.py  —  UPF-NeuroCog v2.0
=========================================
Loads BRFSS 2023 (n≈433,000), extracts mental health,
stress, dietary behaviour, and SDOH covariates, then
produces a stress-behaviour feature matrix.

Real dataset URL:
  BRFSS 2023 combined XPT : https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip
  BRFSS 2023 codebook     : https://www.cdc.gov/brfss/annual_data/2023/pdf/codebook23_llcp-v2-508.pdf

Usage
-----
  python brfss_pipeline.py --skip_download --outdir ../data/brfss
  python brfss_pipeline.py --xpt_path ../data/brfss/LLCP2023.XPT --output ../data/brfss_processed.csv

Changes vs previous version
---------------------------
  1. Diet component fixed: _FRTLT1A/_VEGLT1A are 1 = eats daily, 2 = less than daily,
     so "poor diet" is code 2 (was inverted).
  2. No more fillna(0)/fillna(0.5): missing components stay NaN and the score is the mean
     of the available components, required to have >= min_components of them.
  3. POORHLTH blank-by-skip-pattern is set to 0 when MENTHLTH and PHYSHLTH are both 0.
  4. low_income / low_edu / obese keep NaN instead of turning missing into 0.
  5. Survey-weighted summaries (_LLCPWT) and a printout of requested variables
     that are missing from the file.
  6. --xpt_path / --output args added so the README commands match.
"""

import argparse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────
BRFSS_2023_ZIP = "https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip"
BRFSS_2023_XPT = "LLCP2023.XPT"


def download_brfss(dest_dir: Path) -> Path:
    """Download and unzip BRFSS 2023 XPT if not already cached."""
    xpt_path = dest_dir / BRFSS_2023_XPT
    if xpt_path.exists():
        print(f"  [cache] {xpt_path}")
        return xpt_path

    zip_path = dest_dir / "LLCP2023XPT.zip"
    print("  [download] BRFSS 2023 — this may take a few minutes (~1 GB compressed)…")
    urllib.request.urlretrieve(BRFSS_2023_ZIP, zip_path)
    print(f"  [unzip] {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    assert xpt_path.exists(), f"Expected {BRFSS_2023_XPT} after unzip"
    return xpt_path


# ─────────────────────────────────────────────────────────────
# Variable manifest  (BRFSS 2023 codebook)
# ─────────────────────────────────────────────────────────────
MENTAL_VARS = [
    "MENTHLTH",   # Days mental health not good, past 30 (1-30, 88=none, 77=DK, 99=refused)
    "POORHLTH",   # Days poor health kept from usual activities (skipped if MENTHLTH and PHYSHLTH both 88)
    "PHYSHLTH",   # Days physical health not good
    "DECIDE",     # Difficulty concentrating / remembering (1=Yes, 2=No)
    "DIFFALON",   # Difficulty doing errands alone (1=Yes, 2=No)
]

DIETARY_VARS = [
    "FRUIT2", "FVGREEN", "FVORANG", "VEGETAB2",
    "_FRTLT1A",   # Fruit: 1 = once or more per day, 2 = less than once per day, 9 = missing
    "_VEGLT1A",   # Vegetables: same coding
    "_FRUTSUM", "_VEGESUM",
]

BEHAV_VARS = [
    "_RFBING6",   # Binge drinking (1=No, 2=Yes, 9=missing)
    "SMOKE100",   # Smoked >=100 cigarettes lifetime (1=Yes, 2=No)
    "_RFSMOK3",   # Current smoker (1=No, 2=Yes)
    "EXERANY2",   # Any exercise past 30 days (1=Yes, 2=No)
    "_TOTINDA",   # Leisure-time physical activity (1=Had activity, 2=None)
]

DEMO_VARS = [
    "_STATE",     # State FIPS code (use this to join state-level SVI)
    "_AGE_G",     # Age group (1=18-24 … 6=65+)
    "SEXVAR",       # Sex (1=Male, 2=Female)
    "_RACE",      # 1 White,2 Black,3 AI/AN,4 Asian,5 NHOPI,6 Other,7 Multi,8 Hisp,9 DK
    "_EDUCAG",    # 1 <HS, 2 HS grad, 3 Some college, 4 College grad, 9 DK
    "_INCOMG1",   # Income group (1 lowest … 7 highest, 9 DK)
    "_BMI5CAT",   # 1 Under, 2 Normal, 3 Overweight, 4 Obese
    "EMPLOY1",    # 1 Employed, 2 Self-employed, 3 Out of work, 4 Homemaker, 5 Student, 6 Retired, 7 Unable, 9 Refused
    "_HLTHPL1",   # Health plan (1=Yes, 2=No)
    "_LLCPWT",    # Final design weight
]

ALL_VARS = list(dict.fromkeys(
    MENTAL_VARS + DIETARY_VARS + BEHAV_VARS + DEMO_VARS + ["_PSU", "_STSTR"]
))


# ─────────────────────────────────────────────────────────────
# Load & clean
# ─────────────────────────────────────────────────────────────

def load_brfss(xpt_path: Path) -> pd.DataFrame:
    """Load BRFSS XPT in chunks and keep only analysis variables."""
    print(f"  [load] Reading {xpt_path} (n≈433,000) …")
    parts = []
    for chunk in pd.read_sas(str(xpt_path), format="xport",
                             encoding="latin-1", chunksize=50000):
        present = [c for c in ALL_VARS if c in chunk.columns]
        parts.append(chunk[present])
    df = pd.concat(parts, ignore_index=True)
    print(f"  Loaded {len(df):,} rows × {df.shape[1]} cols")

    missing = sorted(set(ALL_VARS) - set(df.columns))
    if missing:
        print(f"  [warn] Requested but NOT in file: {missing}")
    return df


def clean_brfss(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recode BRFSS variables to analysis-ready numeric fields.

    MENTHLTH/PHYSHLTH/POORHLTH: 1-30 keep; 88 -> 0; 77/99 -> NaN
    DECIDE, DIFFALON: 1=Yes->1, 2=No->0; others NaN
    _RFBING6: 1->0 (no binge), 2->1 (binge); 9->NaN
    EXERANY2: 1->1 (exercised), 2->0; 7/9->NaN
    """
    out = df.copy()

    for col in ["MENTHLTH", "POORHLTH", "PHYSHLTH"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out[col] = out[col].replace(88, 0)
            out[col] = out[col].where(out[col].between(0, 30))

    for col in ["DECIDE", "DIFFALON"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce").map({1: 1, 2: 0})

    if "_RFBING6" in out:
        out["binge_drink"] = pd.to_numeric(out["_RFBING6"], errors="coerce").map({1: 0, 2: 1})

    if "EXERANY2" in out:
        out["any_exercise"] = pd.to_numeric(out["EXERANY2"], errors="coerce").map({1: 1, 2: 0})

    if "SMOKE100" in out:
        out["ever_smoked"] = pd.to_numeric(out["SMOKE100"], errors="coerce").map({1: 1, 2: 0})

    if "SEXVAR" in out:
        out["is_female"] = pd.to_numeric(out["SEXVAR"], errors="coerce").map({2: 1, 1: 0})

    if "EMPLOY1" in out:
        emp = pd.to_numeric(out["EMPLOY1"], errors="coerce")
        out["employed"] = emp.isin([1, 2]).astype(float).where(emp.between(1, 8))

    # POORHLTH is skipped when MENTHLTH and PHYSHLTH are both 0 -> true value is 0 days
    if {"MENTHLTH", "PHYSHLTH", "POORHLTH"} <= set(out.columns):
        skipped = (out["MENTHLTH"] == 0) & (out["PHYSHLTH"] == 0) & out["POORHLTH"].isna()
        out.loc[skipped, "POORHLTH"] = 0

    return out


# ─────────────────────────────────────────────────────────────
# Stress-behaviour composite score
# ─────────────────────────────────────────────────────────────

def compute_stress_score(df: pd.DataFrame, min_components: int = 4) -> pd.DataFrame:
    """
    Composite stress-behaviour score (0-100), a researcher-defined index
    (not a validated clinical instrument).

    Components (each 0-1; score = mean of AVAILABLE components x 100):
      psych_distress : MENTHLTH / 30
      poor_health    : POORHLTH / 30
      cognitive_diff : DECIDE
      inactivity     : 1 - any_exercise
      binge_drink    : binge_drink
      poor_diet      : share of {fruit, vegetables} eaten less than daily

    Rows with fewer than `min_components` available components get NaN.
    """
    comp = pd.DataFrame(index=df.index)

    if "MENTHLTH" in df:     comp["psych_distress"] = df["MENTHLTH"] / 30
    if "POORHLTH" in df:     comp["poor_health"]    = df["POORHLTH"] / 30
    if "DECIDE" in df:       comp["cognitive_diff"] = df["DECIDE"]
    if "any_exercise" in df: comp["inactivity"]     = 1 - df["any_exercise"]
    if "binge_drink" in df:  comp["binge_drink"]    = df["binge_drink"]

    # BRFSS coding: 1 = eats daily (good), 2 = less than daily (poor)  ->  poor = 1
    if "_FRTLT1A" in df and "_VEGLT1A" in df:
        frt = pd.to_numeric(df["_FRTLT1A"], errors="coerce").map({2: 1, 1: 0})
        veg = pd.to_numeric(df["_VEGLT1A"], errors="coerce").map({2: 1, 1: 0})
        comp["poor_diet"] = pd.concat([frt, veg], axis=1).mean(axis=1, skipna=False)
    else:
        print("  [warn] _FRTLT1A/_VEGLT1A not found -> diet component skipped")

    if comp.empty:
        raise ValueError("No stress-score components found in dataframe.")

    n = comp.notna().sum(axis=1)
    score = comp.mean(axis=1) * 100            # skips NaN by default
    df["stress_score"] = score.where(n >= min_components)
    df["stress_score_n_components"] = n
    print(f"  Components used ({comp.shape[1]}): {list(comp.columns)}")
    print(f"  Rows with score: {df['stress_score'].notna().sum():,} of {len(df):,}")
    return df


# ─────────────────────────────────────────────────────────────
# Stratification helpers for SDOH integration
# ─────────────────────────────────────────────────────────────

def add_sdoh_strata(df: pd.DataFrame) -> pd.DataFrame:
    """Add categorical SDOH strata columns for equity analysis (NaN stays NaN)."""
    if "_RACE" in df:
        race_map = {1: "NH-White", 2: "NH-Black", 3: "AI-AN", 4: "Asian",
                    5: "Pacific-Islander", 6: "Other", 7: "Multiracial", 8: "Hispanic"}
        df["race_eth_label"] = pd.to_numeric(df["_RACE"], errors="coerce").map(race_map)

    if "_INCOMG1" in df:
        inc = pd.to_numeric(df["_INCOMG1"], errors="coerce").where(lambda s: s.between(1, 7))
        df["income_group"] = inc
        df["low_income"] = (inc <= 3).astype(float).where(inc.notna())

    if "_EDUCAG" in df:
        edu = pd.to_numeric(df["_EDUCAG"], errors="coerce").where(lambda s: s.between(1, 4))
        df["edu_group"] = edu
        df["low_edu"] = (edu <= 2).astype(float).where(edu.notna())

    if "_BMI5CAT" in df:
        bmi = pd.to_numeric(df["_BMI5CAT"], errors="coerce")
        df["obese"] = (bmi == 4).astype(float).where(bmi.notna())

    return df


# ─────────────────────────────────────────────────────────────
# Weighted summaries
# ─────────────────────────────────────────────────────────────

def wmean(values: pd.Series, weights: pd.Series) -> float:
    m = values.notna() & weights.notna() & (weights > 0)
    if m.sum() == 0:
        return float("nan")
    return float(np.average(values[m], weights=weights[m]))


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="BRFSS 2023 Pipeline — UPF-NeuroCog v2.0")
    parser.add_argument("--outdir", default="data/brfss")
    parser.add_argument("--skip_download", action="store_true",
                        help="Skip download (use if XPT already present)")
    parser.add_argument("--xpt_path", default=None,
                        help="Explicit path to LLCP2023.XPT (overrides --outdir lookup)")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (default: <outdir>/brfss_2023_stress_features.csv)")
    parser.add_argument("--min_components", type=int, default=4,
                        help="Min available score components per respondent (default 4)")
    args = parser.parse_args()

    dest = Path(args.outdir)
    dest.mkdir(parents=True, exist_ok=True)

    if args.xpt_path:
        xpt_path = Path(args.xpt_path)
        assert xpt_path.exists(), f"XPT not found at {xpt_path}"
    elif args.skip_download:
        xpt_path = dest / BRFSS_2023_XPT
        assert xpt_path.exists(), f"XPT not found at {xpt_path}"
    else:
        xpt_path = download_brfss(dest)

    df = load_brfss(xpt_path)
    df = clean_brfss(df)
    df = compute_stress_score(df, min_components=args.min_components)
    df = add_sdoh_strata(df)

    out_path = Path(args.output) if args.output else dest / "brfss_2023_stress_features.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"\n[brfss_pipeline] Saved → {out_path}")
    print(f"  n = {len(df):,}")
    print(f"\nStress score summary (unweighted):\n{df['stress_score'].describe().round(2)}")

    if "_LLCPWT" in df:
        w = pd.to_numeric(df["_LLCPWT"], errors="coerce")
        print(f"\nWeighted mean stress score: {wmean(df['stress_score'], w):.2f}")
        if "race_eth_label" in df:
            print("\nWeighted mean stress score by race/ethnicity:")
            for grp, g in df.groupby("race_eth_label"):
                print(f"  {grp:<18} {wmean(g['stress_score'], w[g.index]):6.2f}  (n={len(g):,})")

    if "race_eth_label" in df:
        print(f"\nRace distribution:\n{df['race_eth_label'].value_counts().head(10)}")


if __name__ == "__main__":
    main()