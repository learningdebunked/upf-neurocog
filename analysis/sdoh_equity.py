"""
sdoh_equity.py  —  UPF-NeuroCog v2.0
=====================================
Equity layer. Aggregates CDC/ATSDR SVI 2022 (county) to STATE level, joins it to a
respondent-level cohort by state FIPS, and reports SURVEY-WEIGHTED stress scores and
fairness diagnostics stratified by state vulnerability and by race/ethnicity.

WHY STATE LEVEL?  The public BRFSS file has no county identifier, so respondents cannot
be linked to county SVI. Every SVI / food-desert measure here is therefore an ECOLOGICAL
(state-level) exposure, and the states matched to respondents are the effective sample size
for any SVI association: 49 for BRFSS 2023 (48 states + DC), because Kentucky and
Pennsylvania are not in the public file. State this limitation in the paper.

Changes vs the previous sdoh_equity.py
--------------------------------------
  1. The old state merge compared state NAMES (SVI 'STATE') with numeric BRFSS '_STATE'
     codes, so every respondent got NaN. It now joins on 2-digit state FIPS.
  2. SVI is aggregated with county-POPULATION weights (was an unweighted county mean),
     and the -999 missing code is handled per column.
  3. Group means, high-risk rates and risk ratios use the survey weight (_LLCPWT).
  4. CLI matches the README: --data_dir, --brfss_csv (alias --cohort), --output.
     The old --svi_csv/--cohort/--outdir/--risk_col/--group_col still work.
  5. Per-state food-desert share (optional) replaces the county merge that could never
     match BRFSS. The USDA download link in the old script is dead (404); download the
     Atlas manually and pass it with --food_desert.

Usage
-----
  python sdoh_equity.py --data_dir ../data/sdoh \\
      --brfss_csv ../data/brfss/brfss_2023_stress_features.csv \\
      --output ../data/sdoh_processed.csv --merged_output ../data/brfss_svi_merged.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SVI_THEME_LABELS = {
    "RPL_THEMES": "svi_overall",
    "RPL_THEME1": "svi_socioeconomic",
    "RPL_THEME2": "svi_household",
    "RPL_THEME3": "svi_minority_language",
    "RPL_THEME4": "svi_housing_transport",
}
SVI_EP_COLS = ["EP_POV150", "EP_UNEMP", "EP_HBURD", "EP_NOHSDP", "EP_UNINSUR",
               "EP_AGE65", "EP_DISABL", "EP_MINRTY", "EP_NOVEH", "EP_NOINT"]
HIGH_VULN_CUTOFF = 0.75   # CDC convention: top quartile of counties = high vulnerability


# ─────────────────────────────────────────────────────────────
# SVI: county -> state
# ─────────────────────────────────────────────────────────────
def load_svi(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"ST": str, "STCNTY": str, "FIPS": str}, low_memory=False)
    need = {"ST", "ST_ABBR", "STATE", "E_TOTPOP"}
    assert need <= set(df.columns), f"SVI file missing columns: {need - set(df.columns)}"
    df["ST"] = df["ST"].str.zfill(2)
    keep = [c for c in list(SVI_THEME_LABELS) + SVI_EP_COLS if c in df.columns]
    df[keep] = df[keep].apply(pd.to_numeric, errors="coerce")
    df[keep] = df[keep].where(df[keep] != -999)          # CDC missing-value code
    df["E_TOTPOP"] = pd.to_numeric(df["E_TOTPOP"], errors="coerce")
    print(f"  [svi] {len(df):,} counties, {df['ST'].nunique()} states/DC")
    return df


def _pop_wavg(g: pd.DataFrame, col: str) -> float:
    m = g[col].notna() & g["E_TOTPOP"].notna() & (g["E_TOTPOP"] > 0)
    return float(np.average(g.loc[m, col], weights=g.loc[m, "E_TOTPOP"])) if m.any() else np.nan


def aggregate_state(svi: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in list(SVI_THEME_LABELS) + SVI_EP_COLS if c in svi.columns]
    rows = []
    for st, g in svi.groupby("ST"):
        r = {"state_fips": st, "state_abbr": g["ST_ABBR"].iloc[0], "state_name": g["STATE"].iloc[0],
             "n_counties": len(g), "total_pop": g["E_TOTPOP"].sum()}
        for c in cols:
            r[SVI_THEME_LABELS.get(c, c.lower())] = _pop_wavg(g, c)
        if "RPL_THEMES" in g:
            hi = g["RPL_THEMES"] >= HIGH_VULN_CUTOFF
            r["pct_pop_high_svi_county"] = 100 * g.loc[hi, "E_TOTPOP"].sum() / g["E_TOTPOP"].sum()
        rows.append(r)
    out = pd.DataFrame(rows)
    out["svi_quartile"] = pd.qcut(out["svi_overall"], 4, labels=[1, 2, 3, 4]).astype(int)  # 4 = most vulnerable
    print(f"  [svi] State table: {len(out)} rows; "
          f"svi_overall {out['svi_overall'].min():.2f}-{out['svi_overall'].max():.2f}")
    return out


# ─────────────────────────────────────────────────────────────
# Optional: USDA Food Access Research Atlas -> state
# ─────────────────────────────────────────────────────────────
def load_food_desert_state(excel_path: str) -> pd.DataFrame:
    """State share of census tracts flagged low-income & low-access (LILATracts_1And10).
    UNTESTED against your file: sheet/column names differ between Atlas releases."""
    xl = pd.ExcelFile(excel_path)
    sheet = next((s for s in xl.sheet_names if "food access" in s.lower() and "atlas" in s.lower()),
                 xl.sheet_names[0])
    df = xl.parse(sheet, dtype={"CensusTract": str})
    assert "LILATracts_1And10" in df.columns, "LILATracts_1And10 column not found in Atlas sheet"
    df["state_fips"] = df["CensusTract"].str.zfill(11).str[:2]
    out = (df.groupby("state_fips")["LILATracts_1And10"].mean().mul(100)
             .rename("pct_tracts_food_desert").reset_index())
    print(f"  [food desert] {len(out)} states from sheet '{sheet}'")
    return out


# ─────────────────────────────────────────────────────────────
# Weighted helpers
# ─────────────────────────────────────────────────────────────
def wmean(v: pd.Series, w: pd.Series) -> float:
    m = v.notna() & w.notna() & (w > 0)
    return float(np.average(v[m], weights=w[m])) if m.any() else np.nan


def wquantile(v: pd.Series, w: pd.Series, q: float) -> float:
    m = v.notna() & w.notna() & (w > 0)
    v, w = v[m].to_numpy(), w[m].to_numpy()
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(cum, q)])


# ─────────────────────────────────────────────────────────────
# Join + stratification
# ─────────────────────────────────────────────────────────────
def join_cohort(cohort_csv: Path, state_tbl: pd.DataFrame, weight_col: str) -> pd.DataFrame:
    b = pd.read_csv(cohort_csv, low_memory=False)
    assert "_STATE" in b.columns, f"_STATE not in {cohort_csv.name}; SVI is joined by state FIPS"
    b["state_fips"] = (pd.to_numeric(b["_STATE"], errors="coerce")
                         .round().astype("Int64").astype(str).str.zfill(2))
    if weight_col not in b.columns:
        print(f"  [warn] weight column {weight_col} not found -> unweighted results")
        b[weight_col] = 1.0
    m = b.merge(state_tbl, on="state_fips", how="left")
    miss = int(m["svi_overall"].isna().sum())
    if miss:
        codes = sorted(m.loc[m["svi_overall"].isna(), "state_fips"].unique())
        print(f"  [join] {miss:,} respondents with no SVI match (FIPS {codes}: territories); "
              f"excluded from SVI strata")
    print(f"  [join] {len(m) - miss:,} of {len(m):,} respondents matched")
    return m


def stratified_tables(m: pd.DataFrame, risk_col: str, group_col: str, weight_col: str) -> pd.DataFrame:
    d = m[m["svi_quartile"].notna() & m[risk_col].notna()].copy()
    w = pd.to_numeric(d[weight_col], errors="coerce")
    rows = []
    for q, g in d.groupby("svi_quartile"):
        rows.append({"stratum": "overall", "group": "all", "svi_quartile": int(q), "n": len(g),
                     "weighted_mean": wmean(g[risk_col], w[g.index])})
    if group_col in d:
        for (grp, q), g in d.groupby([group_col, "svi_quartile"]):
            rows.append({"stratum": group_col, "group": grp, "svi_quartile": int(q), "n": len(g),
                         "weighted_mean": wmean(g[risk_col], w[g.index])})
    for flag in ["low_income", "low_edu"]:
        if flag in d:
            for (val, q), g in d[d[flag].notna()].groupby([flag, "svi_quartile"]):
                rows.append({"stratum": flag, "group": f"{flag}={int(val)}", "svi_quartile": int(q),
                             "n": len(g), "weighted_mean": wmean(g[risk_col], w[g.index])})
    return pd.DataFrame(rows)


def fairness_diagnostics(m: pd.DataFrame, risk_col: str, group_col: str, weight_col: str,
                         reference_group: str = "NH-White") -> pd.DataFrame:
    """Survey-weighted group comparison. High risk = weighted top quartile of risk_col.
    demographic_parity_diff = |P(high|group) - P(high|reference)|; risk ratio vs reference."""
    d = m[m["svi_quartile"].notna() & m[risk_col].notna() & m[group_col].notna()].copy()
    w = pd.to_numeric(d[weight_col], errors="coerce")
    thr = wquantile(d[risk_col], w, 0.75)
    d["_high"] = (d[risk_col] >= thr).astype(float)

    ref = d[d[group_col] == reference_group]
    ref_rate = wmean(ref["_high"], w[ref.index])
    ref_mean = wmean(ref[risk_col], w[ref.index])
    rows = []
    for grp, g in d.groupby(group_col):
        rate, mean = wmean(g["_high"], w[g.index]), wmean(g[risk_col], w[g.index])
        rows.append({"group": grp, "n": len(g), "weighted_mean_risk": mean,
                     "high_risk_rate": rate, "demographic_parity_diff": abs(rate - ref_rate),
                     "mean_risk_ratio": mean / ref_mean if ref_mean else np.nan})
    print(f"  [fairness] high-risk threshold (weighted 75th pct) = {thr:.2f}; reference = {reference_group}")
    return pd.DataFrame(rows).sort_values("weighted_mean_risk", ascending=False)


def state_level_association(m: pd.DataFrame, risk_col: str, weight_col: str) -> None:
    d = m[m["svi_overall"].notna() & m[risk_col].notna()]
    st = pd.DataFrame({
        "risk": d.groupby("state_fips").apply(
            lambda g: wmean(g[risk_col], pd.to_numeric(g[weight_col], errors="coerce")), include_groups=False),
        "svi": d.groupby("state_fips")["svi_overall"].first()}).dropna()
    print(f"\nState-level association (n = {len(st)} states):")
    try:
        from scipy.stats import spearmanr
        rho, p = spearmanr(st["svi"], st["risk"])
        print(f"  Spearman rho (state SVI vs weighted mean {risk_col}) = {rho:.3f}, p = {p:.4f}")
    except ImportError:
        print(f"  Pearson r = {st['svi'].corr(st['risk']):.3f}  (install scipy for Spearman + p)")
    print(f"  NOTE: ecological, state-level, {len(st)} units; not an individual-level effect.")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="SDOH equity layer — UPF-NeuroCog v2.0")
    ap.add_argument("--data_dir", default=None, help="Folder containing SVI2022_US_county.csv")
    ap.add_argument("--svi_csv", default=None, help="Explicit path to the SVI county CSV")
    ap.add_argument("--brfss_csv", "--cohort", dest="brfss_csv", default=None,
                    help="Respondent-level CSV with _STATE, weight and risk columns "
                         "(e.g. brfss_2023_stress_features.csv)")
    ap.add_argument("--output", default=None, help="State-level SVI CSV to write")
    ap.add_argument("--outdir", default=None, help="Output folder (used if --output is not given)")
    ap.add_argument("--merged_output", default=None, help="Optional respondent-level cohort + SVI CSV")
    ap.add_argument("--food_desert", default=None, help="USDA Food Access Atlas .xlsx (optional)")
    ap.add_argument("--risk_col", default="stress_score")
    ap.add_argument("--group_col", default="race_eth_label")
    ap.add_argument("--weight_col", default="_LLCPWT")
    ap.add_argument("--reference_group", default="NH-White")
    args = ap.parse_args()

    if args.svi_csv:
        svi_path = Path(args.svi_csv)
    elif args.data_dir:
        svi_path = Path(args.data_dir) / "SVI2022_US_county.csv"
    else:
        ap.error("Provide --svi_csv or --data_dir")
    assert svi_path.exists(), f"SVI file not found: {svi_path}"

    if args.output:
        out = Path(args.output)
    else:
        out = Path(args.outdir or "data/sdoh_equity") / "sdoh_processed.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    state_tbl = aggregate_state(load_svi(svi_path))
    if args.food_desert:
        state_tbl = state_tbl.merge(load_food_desert_state(args.food_desert), on="state_fips", how="left")
    state_tbl.to_csv(out, index=False)
    print(f"\n[sdoh_equity] Saved state SVI table -> {out}")

    if not args.brfss_csv:
        return

    m = join_cohort(Path(args.brfss_csv), state_tbl, args.weight_col)
    assert args.risk_col in m.columns, f"{args.risk_col} not in cohort file"

    strata = stratified_tables(m, args.risk_col, args.group_col, args.weight_col)
    strata_path = out.with_name(f"{out.stem}_strata.csv")
    strata.to_csv(strata_path, index=False)
    ov = strata[strata["stratum"] == "overall"].sort_values("svi_quartile")
    print(f"[sdoh_equity] Saved strata table -> {strata_path}")
    print(f"\nWeighted mean {args.risk_col} by state SVI quartile (1 = least, 4 = most vulnerable):")
    print(ov[["svi_quartile", "n", "weighted_mean"]].round(2).to_string(index=False))
    if len(ov) == 4:
        print(f"  Q4 - Q1 gap = {ov['weighted_mean'].iloc[-1] - ov['weighted_mean'].iloc[0]:.2f} points")

    if args.group_col in m.columns:
        fair = fairness_diagnostics(m, args.risk_col, args.group_col, args.weight_col, args.reference_group)
        fair_path = out.with_name(f"{out.stem}_fairness_{args.group_col}.csv")
        fair.to_csv(fair_path, index=False)
        print(f"\n[sdoh_equity] Fairness diagnostics -> {fair_path}")
        print(fair.round(3).to_string(index=False))
    else:
        print(f"  [warn] group column '{args.group_col}' not found; fairness table skipped")

    state_level_association(m, args.risk_col, args.weight_col)

    if args.merged_output:
        mo = Path(args.merged_output)
        mo.parent.mkdir(parents=True, exist_ok=True)
        m.to_csv(mo, index=False)
        print(f"\n[sdoh_equity] Saved merged respondent file -> {mo}")


if __name__ == "__main__":
    main()