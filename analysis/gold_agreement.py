"""
gold_agreement.py  —  UPF-NeuroCog v2.0
========================================
Validates the NOVA classifier against a hand-labelled gold sample.

Step 1  Inter-rater agreement between two independent labellers (Cohen's kappa, 4-class and
        UPF-vs-not), and a list of disagreements to resolve together.
Step 2  Builds the consensus gold set (agreed labels + resolved disagreements).
Step 3  Scores the classifier output against the consensus: accuracy, UPF-vs-not
        sensitivity / specificity / precision, confusion matrix, by sampling stratum.
        Optionally scores the rule baseline on the same foods for comparison.

Usage
-----
  # first pass: agreement + disagreement list
  python gold_agreement.py --rater1 ../data/gold_to_label.csv --rater2 ../data/gold_to_label_rater2.csv \\
         --pred ../data/nova_classified.csv --pred_rule ../data/nova_rule.csv

  # after resolving disagreements: fill 'final_nova' in ../data/gold_disagreements.csv, then
  python gold_agreement.py --rater1 ... --rater2 ... --pred ... \\
         --adjudicated ../data/gold_disagreements.csv --min_upf_accuracy 0.85

Gold-set caveats to report: the sample is STRATIFIED (top-energy foods + random others), so
overall accuracy is not a population estimate; read the per-stratum rows.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS = [1, 2, 3, 4]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(float(c - h), 3), round(float(c + h), 3))


def read(path: str, label_col: str) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"DR1IFDCD": str}, encoding="utf-8-sig")
    d[label_col] = pd.to_numeric(d[label_col], errors="coerce")
    bad = d[label_col].notna() & ~d[label_col].isin(LABELS)
    if bad.any():
        raise SystemExit(f"{path}: {int(bad.sum())} labels outside 1-4 (e.g. row {d.index[bad][0] + 2})")
    return d


def key_for(*frames) -> str:
    return "DR1IFDCD" if all("DR1IFDCD" in f.columns for f in frames) else "food_description"


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = len(y_true)
    acc_k = int((y_true == y_pred).sum())
    t4, p4 = y_true == 4, y_pred == 4
    tp, fp, fn, tn = int((t4 & p4).sum()), int((~t4 & p4).sum()), int((t4 & ~p4).sum()), int((~t4 & ~p4).sum())
    safe = lambda a, b: round(a / b, 3) if b else None
    return {"n": n, "accuracy_4class": round(acc_k / n, 3), "accuracy_4class_ci95": wilson(acc_k, n),
            "upf_accuracy": round((tp + tn) / n, 3), "upf_accuracy_ci95": wilson(tp + tn, n),
            "upf_sensitivity": safe(tp, tp + fn), "upf_specificity": safe(tn, tn + fp),
            "upf_precision": safe(tp, tp + fp),
            "confusion_true_rows_pred_cols_1to4": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()}


def main():
    ap = argparse.ArgumentParser(description="Gold-label agreement and classifier validation")
    ap.add_argument("--rater1", required=True)
    ap.add_argument("--rater2", default=None, help="Second labeller's file (omit for single-rater gold)")
    ap.add_argument("--pred", required=True, help="Classifier output CSV (nova_group per food)")
    ap.add_argument("--pred_rule", default=None, help="Optional rule-baseline output, scored on the same foods")
    ap.add_argument("--adjudicated", default=None,
                    help="CSV with the disagreement rows and a filled 'final_nova' column")
    ap.add_argument("--disagreements_out", default="../data/gold_disagreements.csv")
    ap.add_argument("--consensus_out", default="../data/gold_consensus.csv")
    ap.add_argument("--output", default="../results/gold_validation.json")
    ap.add_argument("--min_upf_accuracy", type=float, default=None,
                    help="Pre-specified acceptance threshold for UPF-vs-not accuracy")
    args = ap.parse_args()

    r1 = read(args.rater1, "nova_group")
    n_blank = int(r1["nova_group"].isna().sum())
    print(f"Rater 1: {len(r1)} foods, {n_blank} unlabelled")
    if n_blank == len(r1):
        raise SystemExit("\nRater 1 has no labels yet. Fill the nova_group column (1, 2, 3 or 4) in "
                         f"{args.rater1}, save as CSV, and rerun.")
    result = {"n_gold_rows": int(len(r1))}

    if args.rater2:
        r2 = read(args.rater2, "nova_group")
        print(f"Rater 2: {len(r2)} foods, {int(r2['nova_group'].isna().sum())} unlabelled")
        key = key_for(r1, r2)
        m = r1[[key, "food_description", "nova_group"] + (["stratum"] if "stratum" in r1 else [])] \
            .merge(r2[[key, "nova_group"]], on=key, suffixes=("_r1", "_r2"))
        both = m.dropna(subset=["nova_group_r1", "nova_group_r2"]).copy()
        if both.empty:
            raise SystemExit("\nNo food has a label from BOTH raters yet (rater 1 labelled "
                             f"{int(m['nova_group_r1'].notna().sum())}, rater 2 labelled "
                             f"{int(m['nova_group_r2'].notna().sum())}). Finish both sheets and rerun, "
                             "or run with --rater1 only for a single-rater gold set.")
        a, b = both["nova_group_r1"].astype(int), both["nova_group_r2"].astype(int)
        agree = float((a == b).mean())
        k4 = cohen_kappa_score(a, b)
        kb = cohen_kappa_score(a == 4, b == 4)
        print(f"\nInter-rater agreement on {len(both)} foods labelled by both:")
        print(f"  raw agreement          : {agree:.3f}")
        print(f"  Cohen's kappa (4-class): {k4:.3f}")
        print(f"  Cohen's kappa (UPF vs not): {kb:.3f}")
        result["inter_rater"] = {"n": int(len(both)), "raw_agreement": round(agree, 3),
                                 "kappa_4class": round(float(k4), 3), "kappa_upf_binary": round(float(kb), 3)}

        dis = both[a != b].copy()
        dis["final_nova"] = ""
        dis.to_csv(args.disagreements_out, index=False)
        print(f"  {len(dis)} disagreements written to {args.disagreements_out} "
              f"(resolve together, fill 'final_nova', rerun with --adjudicated)")

        gold = both[a == b][[key, "food_description", "nova_group_r1"]].rename(columns={"nova_group_r1": "gold"})
        if "stratum" in both:
            gold["stratum"] = both.loc[gold.index, "stratum"]
        if args.adjudicated:
            adj = pd.read_csv(args.adjudicated, dtype={"DR1IFDCD": str}, encoding="utf-8-sig")
            adj["final_nova"] = pd.to_numeric(adj["final_nova"], errors="coerce")
            adj = adj[adj["final_nova"].isin(LABELS)]
            extra = both.merge(adj[[key, "final_nova"]], on=key)[[key, "food_description", "final_nova"]] \
                        .rename(columns={"final_nova": "gold"})
            if "stratum" in both:
                extra["stratum"] = both.set_index(key).loc[extra[key], "stratum"].to_numpy()
            gold = pd.concat([gold, extra], ignore_index=True)
            print(f"  consensus = {len(gold) - len(extra)} agreed + {len(extra)} adjudicated")
        else:
            print(f"  consensus = {len(gold)} agreed-only labels (disagreements excluded: optimistic!)")
        result["consensus_includes_adjudicated"] = bool(args.adjudicated)
    else:
        print("\n[warn] single-rater gold: no agreement statistic. Say so in the paper.")
        key = key_for(r1)
        cols = [key, "food_description", "nova_group"] + (["stratum"] if "stratum" in r1 else [])
        gold = r1.dropna(subset=["nova_group"])[cols].rename(columns={"nova_group": "gold"})
    gold["gold"] = gold["gold"].astype(int)
    gold.to_csv(args.consensus_out, index=False)

    def eval_pred(path: str, name: str):
        p = pd.read_csv(path, dtype={"DR1IFDCD": str}, encoding="utf-8-sig")
        k = key if key in p.columns else "food_description"
        g = gold if k == key else gold
        p = p.drop_duplicates(k)[[k, "nova_group"] + (["method"] if "method" in p else [])]
        mm = g.merge(p, on=k, how="inner").dropna(subset=["nova_group"])
        y, yp = mm["gold"].to_numpy(int), mm["nova_group"].to_numpy(int)
        res = score(y, yp)
        print(f"\n{name} vs consensus gold (n = {res['n']}):")
        print(f"  4-class accuracy {res['accuracy_4class']} {res['accuracy_4class_ci95']}")
        print(f"  UPF vs not accuracy {res['upf_accuracy']} {res['upf_accuracy_ci95']}; "
              f"sensitivity {res['upf_sensitivity']}, specificity {res['upf_specificity']}, "
              f"precision {res['upf_precision']}")
        print("  confusion (rows = gold 1-4, cols = predicted 1-4):")
        for lab, row in zip(LABELS, res["confusion_true_rows_pred_cols_1to4"]):
            print(f"    {lab}: {row}")
        if "stratum" in mm:
            res["by_stratum"] = {}
            for s, gg in mm.groupby("stratum"):
                r = score(gg["gold"].to_numpy(int), gg["nova_group"].to_numpy(int))
                res["by_stratum"][s] = {"n": r["n"], "accuracy_4class": r["accuracy_4class"],
                                        "upf_accuracy": r["upf_accuracy"]}
                print(f"  [{s}] n={r['n']}  4-class {r['accuracy_4class']}  UPF-vs-not {r['upf_accuracy']}")
        if "method" in mm:
            res["n_rule_fallback_in_gold"] = int((mm["method"] == "rule_fallback").sum())
        return res

    result["classifier"] = eval_pred(args.pred, "LLM classifier")
    if args.pred_rule:
        result["rule_baseline"] = eval_pred(args.pred_rule, "Rule baseline")

    if args.min_upf_accuracy is not None:
        ok = result["classifier"]["upf_accuracy"] >= args.min_upf_accuracy
        result["acceptance"] = {"rule": f"UPF-vs-not accuracy >= {args.min_upf_accuracy}", "passed": bool(ok)}
        print(f"\nPre-specified rule (UPF accuracy >= {args.min_upf_accuracy}): {'PASSED' if ok else 'NOT MET'}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()