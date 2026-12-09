"""
upf_fatigue_analysis.py  —  UPF-NeuroCog v2.0
==============================================
Individual-level analysis in NHANES 2017-March 2020 (adults): is the share of energy from
ultra-processed food (UPF, NOVA group 4) associated with frequent tiredness and trouble
concentrating (PHQ-9 items DPQ040 / DPQ070, measured in the same people)?

Outcome and exposure are measured separately, so the label is NOT built from the model
inputs (unlike the old integrated-cohort design).

Part A  Survey-weighted logistic regression (odds ratios)
        - exposure: UPF energy share per 10 percentage points, and by weighted quartile
        - M1 unadjusted; M2 + age, sex, race/ethnicity, poverty ratio, education (PRIMARY);
          M3 = M2 + BMI + total energy (BMI may lie on the causal path, so M3 is secondary)
        - weights: dietary day-1 weight (wt_diet_d1); variance: Taylor linearisation using
          NHANES strata and PSUs (stratified cluster sandwich), t-distribution with
          (#PSU - #strata) degrees of freedom. Complete cases per model.
Part B  Prediction check (primary outcome): gradient-boosted trees, 5-fold cross-validated
        out-of-fold AUROC with and without UPF share, and the paired bootstrap difference.
        Metrics are out-of-fold, never on the training data.

Usage
-----
  python nhanes_pipeline.py --cycles 2019 --outdir ../data/nhanes --nova_csv ../data/nova_classified.csv
  python upf_fatigue_analysis.py --cohort ../data/nhanes/nhanes_2017_2020_merged.csv --tag final

  Use --tag dev_rule (or any tag starting with 'dev') for test runs on the rule-based NOVA
  baseline. Those results are for debugging only and must not be reported.

Associations only: this is cross-sectional, so no causal wording.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

OUTCOMES = {
    "fatigue_symptom":     "Frequent tiredness or concentration problems",
    "tired_often":         "Frequent tiredness / low energy",
    "concentration_often": "Frequent trouble concentrating",
}
PRIMARY = "fatigue_symptom"
EXPOSURE = "upf_energy_pct"
WEIGHT = "wt_diet_d1"
RACE_REF = "NH White"

MODELS = {
    "M1_unadjusted":       {"num": [], "cat": []},
    "M2_sociodemographic": {"num": ["age10", "is_female", "poverty_ratio"],
                            "cat": ["race_eth_label", "education"]},
    "M3_plus_bmi_energy":  {"num": ["age10", "is_female", "poverty_ratio", "bmi", "kcal100"],
                            "cat": ["race_eth_label", "education"]},
}

ML_FEATURES = ["age", "is_female", "race_eth", "poverty_ratio", "education", "bmi", "hba1c_pct",
               "sbp", "dbp", "total_energy_kcal", "sugar_g", "sodium_mg", "fiber_g",
               "protein_g", "carb_g", "fat_g"]


# ─────────────────────────────────────────────────────────────
# Weighted helpers
# ─────────────────────────────────────────────────────────────
def wquantile(v: np.ndarray, w: np.ndarray, qs) -> np.ndarray:
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = np.cumsum(w) / w.sum()
    return np.array([v[min(np.searchsorted(cum, q), len(v) - 1)] for q in qs])


def weighted_logit(X: np.ndarray, y: np.ndarray, w: np.ndarray,
                   strata: np.ndarray, psu: np.ndarray, max_iter: int = 100):
    """Weighted logistic regression (IRLS) with a Taylor-linearisation covariance:
    PSU score totals are centred within strata, scaled by n_h / (n_h - 1)."""
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        mu_var = np.clip(p * (1 - p), 1e-12, None)
        W = w * mu_var
        z = eta + (y - p) / mu_var
        new = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (W * z))
        done = np.max(np.abs(new - beta)) < 1e-10
        beta = new
        if done:
            break
    p = 1.0 / (1.0 + np.exp(-(X @ beta)))
    bread = np.linalg.inv(X.T @ (X * (w * p * (1 - p))[:, None]))

    scores = X * (w * (y - p))[:, None]
    frame = pd.DataFrame(scores)
    frame["_s"], frame["_c"] = strata, psu
    totals = frame.groupby(["_s", "_c"]).sum()                      # PSU score totals
    meat = np.zeros((k, k))
    lonely = 0
    for _, g in totals.groupby(level=0):
        nh = len(g)
        if nh < 2:
            lonely += 1
            continue
        centred = g.to_numpy() - g.to_numpy().mean(axis=0)
        meat += nh / (nh - 1) * centred.T @ centred
    cov = bread @ meat @ bread
    n_psu, n_strata = len(totals), totals.index.get_level_values(0).nunique()
    return beta, cov, max(n_psu - n_strata, 1), lonely


def build_design(d: pd.DataFrame, num: list, cat: list, extra: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({"const": 1.0}, index=d.index)
    for c in num:
        X[c] = d[c].astype(float)
    for c in cat:
        dummies = pd.get_dummies(d[c].astype(str), prefix=c, dtype=float)
        ref = f"{c}_{RACE_REF}" if f"{c}_{RACE_REF}" in dummies else dummies.sum().idxmax()
        X = X.join(dummies.drop(columns=ref))
    return X.join(extra)


# ─────────────────────────────────────────────────────────────
# Part A: odds ratios
# ─────────────────────────────────────────────────────────────
def odds_ratios(df: pd.DataFrame, outcome: str) -> list:
    rows = []
    for mname, spec in MODELS.items():
        need = [outcome, EXPOSURE, "upf_q", WEIGHT, "psu", "strata"] + spec["num"] + spec["cat"]
        d = df.dropna(subset=need).copy()
        if d[outcome].nunique() < 2 or len(d) < 200:
            continue
        w = d[WEIGHT].to_numpy(float)
        w = w / w.mean()
        y = d[outcome].to_numpy(float)
        forms = {
            "per_10pp":  pd.DataFrame({"upf_per_10pp": d[EXPOSURE] / 10.0}, index=d.index),
            "quartiles": pd.get_dummies(d["upf_q"].astype(int), prefix="UPF_Q", dtype=float)
                           .drop(columns="UPF_Q_1"),
            "trend":     pd.DataFrame({"upf_quartile_trend": d["upf_q"].astype(float)}, index=d.index),
        }
        for form, extra in forms.items():
            X = build_design(d, spec["num"], spec["cat"], extra)
            beta, cov, ddf, lonely = weighted_logit(
                X.to_numpy(), y, w, d["strata"].to_numpy(), d["psu"].to_numpy())
            tcrit = stats.t.ppf(0.975, ddf)
            for term in extra.columns:
                j = list(X.columns).index(term)
                se = float(np.sqrt(cov[j, j]))
                rows.append({
                    "outcome": outcome, "model": mname, "form": form, "term": term,
                    "OR": float(np.exp(beta[j])),
                    "CI_low": float(np.exp(beta[j] - tcrit * se)),
                    "CI_high": float(np.exp(beta[j] + tcrit * se)),
                    "p": float(2 * stats.t.sf(abs(beta[j] / se), ddf)),
                    "n": int(len(d)), "events": int(y.sum()), "design_df": int(ddf)})
    return rows


# ─────────────────────────────────────────────────────────────
# Part B: cross-validated prediction check
# ─────────────────────────────────────────────────────────────
def make_model(seed: int):
    try:
        import xgboost as xgb
        return xgb.XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=10, eval_metric="auc",
            random_state=seed, tree_method="hist", n_jobs=-1), "xgboost"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, random_state=seed), "sklearn-hgb"


def oof_predictions(X: pd.DataFrame, y: np.ndarray, w: np.ndarray, seed: int) -> np.ndarray:
    oof = np.zeros(len(y))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y):
        model, _ = make_model(seed)
        model.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1]
    return oof


def prediction_check(df: pd.DataFrame, outcome: str, seed: int, figures: Path, results: Path,
                     tag: str) -> dict:
    feats = [f for f in ML_FEATURES if f in df.columns]
    d = df.dropna(subset=[outcome, EXPOSURE, WEIGHT]).copy()
    for c in feats:                                            # trees need numeric input
        if not pd.api.types.is_numeric_dtype(d[c]):
            codes = d[c].astype("category").cat.codes
            d[c] = codes.where(codes >= 0, np.nan).astype(float)
    y = d[outcome].to_numpy(int)
    w = d[WEIGHT].to_numpy(float)
    w = w / w.mean()
    X_base, X_full = d[feats], d[feats + [EXPOSURE]]          # NaNs are handled natively by the trees

    p_base = oof_predictions(X_base, y, w, seed)
    p_full = oof_predictions(X_full, y, w, seed)
    auc = lambda p, idx=slice(None): roc_auc_score(y[idx], p[idx], sample_weight=w[idx])
    auc_u = lambda p, idx=slice(None): roc_auc_score(y[idx], p[idx])

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(500):                                       # paired bootstrap, ignores survey design
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        deltas.append(auc(p_full, idx) - auc(p_base, idx))
    _, name = make_model(seed)

    out = {"outcome": outcome, "n": int(len(y)), "events": int(y.sum()), "learner": name,
           "n_features_base": len(feats),
           "oof_auroc_weighted_base": round(auc(p_base), 4), "oof_auroc_weighted_full": round(auc(p_full), 4),
           "oof_auroc_unweighted_base": round(auc_u(p_base), 4), "oof_auroc_unweighted_full": round(auc_u(p_full), 4),
           "delta_auroc_weighted": round(auc(p_full) - auc(p_base), 4),
           "delta_auroc_ci95": [round(float(np.percentile(deltas, 2.5)), 4),
                                round(float(np.percentile(deltas, 97.5)), 4)]}

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for p, lab in ((p_base, "without UPF share"), (p_full, "with UPF share")):
            fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
            ax.plot(fpr, tpr, lw=2, label=f"{lab} (AUROC {auc(p):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title("Out-of-fold ROC, 5-fold CV"); ax.legend(loc="lower right")
        fig.tight_layout(); fig.savefig(figures / f"upf_fatigue_{tag}_roc.png", dpi=150); plt.close(fig)
    except ImportError:
        pass

    if name == "xgboost":                                       # descriptive SHAP on a full-data fit
        try:
            import shap
            model, _ = make_model(seed)
            model.fit(X_full, y, sample_weight=w)
            sample = X_full.sample(min(3000, len(X_full)), random_state=seed)
            sv = shap.TreeExplainer(model).shap_values(sample)
            imp = (pd.DataFrame({"feature": X_full.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)})
                     .sort_values("mean_abs_shap", ascending=False))
            imp.to_csv(results / f"upf_fatigue_{tag}_shap.csv", index=False)
            out["shap_rank_of_upf"] = int(list(imp["feature"]).index(EXPOSURE) + 1)
            out["shap_note"] = "descriptive; model fitted on all data; not a causal importance"
        except ImportError:
            out["shap_note"] = "shap not installed"
    return out


# ─────────────────────────────────────────────────────────────
# Forest plot
# ─────────────────────────────────────────────────────────────
def forest_plot(table: pd.DataFrame, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    t = table[(table.form == "per_10pp")].reset_index(drop=True)
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(t) + 1.5))
    for i, r in t.iterrows():
        ax.plot([r.CI_low, r.CI_high], [i, i], "k-", lw=1.5)
        ax.plot(r.OR, i, "ko")
    ax.axvline(1, color="grey", ls="--")
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{OUTCOMES[r.outcome][:34]} | {r.model.split('_')[0]}" for r in t.itertuples()])
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio per 10 percentage-point higher UPF energy share (95% CI)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    need = [EXPOSURE, WEIGHT, "psu", "strata", "age", "is_female", "race_eth_label", "education",
            "poverty_ratio", "bmi", "total_energy_kcal"] + list(OUTCOMES)
    missing = [c for c in need if c not in df.columns]
    if EXPOSURE in missing:
        raise SystemExit(f"'{EXPOSURE}' not in the cohort file. Run nhanes_pipeline.py with "
                         f"--nova_csv <NOVA csv with DR1IFDCD, nova_group> first.")
    if missing:
        raise SystemExit(f"Cohort file is missing columns: {missing}")
    df = df.copy()
    df["age10"] = df["age"] / 10.0
    df["kcal100"] = df["total_energy_kcal"] / 100.0
    ok = df[EXPOSURE].notna() & df[WEIGHT].notna() & (df[WEIGHT] > 0)
    cuts = wquantile(df.loc[ok, EXPOSURE].to_numpy(float), df.loc[ok, WEIGHT].to_numpy(float),
                     [0.25, 0.5, 0.75])
    df["upf_q"] = np.where(df[EXPOSURE].notna(), 1 + (df[EXPOSURE] > cuts[0]).astype(int)
                           + (df[EXPOSURE] > cuts[1]).astype(int) + (df[EXPOSURE] > cuts[2]).astype(int),
                           np.nan)
    print(f"  UPF weighted quartile cut-points (% energy): {np.round(cuts, 1).tolist()}")
    return df


def main():
    ap = argparse.ArgumentParser(description="UPF energy share vs PHQ-9 fatigue — NHANES")
    ap.add_argument("--cohort", default="../data/nhanes/nhanes_2017_2020_merged.csv")
    ap.add_argument("--output", default="../results")
    ap.add_argument("--figures", default="../figures")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out, fig = Path(args.output), Path(args.figures)
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    if args.tag.startswith("dev"):
        print("\n*** DEVELOPMENT RUN: for debugging only (e.g. rule-based NOVA). DO NOT REPORT. ***\n")

    df = prepare(pd.read_csv(args.cohort, low_memory=False))
    print(f"  Adults in cohort: {len(df):,}")
    for o, label in OUTCOMES.items():
        m = df[o].notna()
        prev = np.average(df.loc[m, o], weights=df.loc[m, WEIGHT])
        print(f"  {o:<20} n={m.sum():>6,}  weighted prevalence {100 * prev:5.1f}%")

    rows = []
    for o in OUTCOMES:
        rows += odds_ratios(df, o)
    table = pd.DataFrame(rows)
    table.to_csv(out / f"upf_fatigue_{args.tag}_odds_ratios.csv", index=False)
    forest_plot(table, fig / f"upf_fatigue_{args.tag}_forest.png")

    show = table[(table.form == "per_10pp") & (table.outcome == PRIMARY)]
    print("\nPRIMARY outcome, OR per 10 percentage-point higher UPF share:")
    print(show[["model", "OR", "CI_low", "CI_high", "p", "n", "events"]].round(3).to_string(index=False))
    q = table[(table.form == "quartiles") & (table.outcome == PRIMARY) & (table.model == "M2_sociodemographic")]
    print("\nPRIMARY, M2, UPF quartiles vs Q1:")
    print(q[["term", "OR", "CI_low", "CI_high", "p"]].round(3).to_string(index=False))
    tr = table[(table.form == "trend") & (table.outcome == PRIMARY) & (table.model == "M2_sociodemographic")]
    if not tr.empty:
        print(f"  p for trend across quartiles (M2): {tr.p.iloc[0]:.4f}")

    metrics = prediction_check(df, PRIMARY, args.seed, fig, out, args.tag)
    with open(out / f"upf_fatigue_{args.tag}_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print("\nPrediction check (out-of-fold, 5-fold CV):")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved tables to {out}, figures to {fig}")


if __name__ == "__main__":
    main()