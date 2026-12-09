"""
nova_prepare_input.py  —  UPF-NeuroCog v2.0
============================================
Builds the input for nova_llm_classifier.py: one row per UNIQUE NHANES food code that
appears in the day-1 individual foods file, with its text description from CDC's
food-code lookup file (DRXFCD).

Output columns: DR1IFDCD, food_description, n_records, total_kcal

Usage
-----
  python nova_prepare_input.py
  python nova_prepare_input.py --nhanes_dir ../data/nhanes/nhanes_2019 --output ../data/nova_input.csv

Expects (in --nhanes_dir): DR1IFF_P.XPT and DRXFCD_P.XPT
"""

import argparse
from pathlib import Path

import pandas as pd

CODE_CANDIDATES = ["DRXFDCD", "DR1IFDCD"]          # food code column in the lookup file
DESC_CANDIDATES = ["DRXFCLD", "DRXFCSD"]           # long description preferred, then short


def pick(columns, candidates, what):
    for c in candidates:
        if c in columns:
            return c
    raise SystemExit(f"Could not find the {what} column. Tried {candidates}. "
                     f"Columns in the lookup file: {list(columns)}")


def build_input(foods: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """foods: DR1IFDCD + DR1IKCAL per record; lookup: CDC food-code table."""
    code_col = pick(lookup.columns, CODE_CANDIDATES, "food code")
    desc_col = pick(lookup.columns, DESC_CANDIDATES, "description")
    print(f"  lookup columns used: code={code_col}, description={desc_col}")

    foods = foods.copy()
    foods["DR1IFDCD"] = pd.to_numeric(foods["DR1IFDCD"], errors="coerce")
    foods["DR1IKCAL"] = pd.to_numeric(foods["DR1IKCAL"], errors="coerce").fillna(0.0)
    per_code = (foods.dropna(subset=["DR1IFDCD"])
                     .groupby("DR1IFDCD")
                     .agg(n_records=("DR1IFDCD", "size"), total_kcal=("DR1IKCAL", "sum"))
                     .reset_index())

    lk = lookup[[code_col, desc_col]].copy()
    lk.columns = ["DR1IFDCD", "food_description"]
    lk["DR1IFDCD"] = pd.to_numeric(lk["DR1IFDCD"], errors="coerce")
    lk["food_description"] = lk["food_description"].astype(str).str.strip()
    lk = lk.dropna(subset=["DR1IFDCD"]).drop_duplicates("DR1IFDCD")

    out = per_code.merge(lk, on="DR1IFDCD", how="left")
    missing = out["food_description"].isna() | out["food_description"].isin(["", "nan"])
    if missing.any():
        cov = 100 * out.loc[~missing, "total_kcal"].sum() / out["total_kcal"].sum()
        print(f"  [warn] {missing.sum():,} food codes have no description "
              f"({100 - cov:.2f}% of energy); they are dropped")
    out = out.loc[~missing].copy()
    out["DR1IFDCD"] = out["DR1IFDCD"].astype("int64")
    return out[["DR1IFDCD", "food_description", "n_records", "total_kcal"]].sort_values("DR1IFDCD")


def main():
    ap = argparse.ArgumentParser(description="Build NOVA classifier input from NHANES files")
    ap.add_argument("--nhanes_dir", default="../data/nhanes/nhanes_2019")
    ap.add_argument("--foods_file", default="DR1IFF_P.XPT")
    ap.add_argument("--lookup_file", default="DRXFCD_P.XPT")
    ap.add_argument("--output", default="../data/nova_input.csv")
    args = ap.parse_args()

    d = Path(args.nhanes_dir)
    foods = pd.read_sas(str(d / args.foods_file), format="xport", encoding="latin-1")
    lookup = pd.read_sas(str(d / args.lookup_file), format="xport", encoding="latin-1")
    print(f"  food records: {len(foods):,}   lookup rows: {len(lookup):,}")

    out = build_input(foods[["DR1IFDCD", "DR1IKCAL"]], lookup)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"[nova_prepare_input] {len(out):,} unique foods -> {args.output}")
    print(out.head(5).to_string(index=False))


if __name__ == "__main__":
    main()