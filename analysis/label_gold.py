"""
label_gold.py  —  UPF-NeuroCog v2.0
====================================
Terminal labelling helper for the gold sheet (no Excel needed, so DR1IFDCD cannot be mangled).
Shows one food at a time (description only: no sampling stratum, no model label), saves after
every answer, and resumes where you stopped.

  python label_gold.py --file ../data/gold_to_label.csv            # you
  python label_gold.py --file ../data/gold_to_label_rater2.csv     # second labeller, own copy

Keys:  1 2 3 4 = NOVA group (a digit is enough; "group 3" or "g3" also work) |
       n = add a note to this food | s = skip for now |
       b = go back one food | ? = show NOVA definitions | q = quit (progress is saved)

Change vs previous version: an answer such as "Group 3" is accepted (the single digit 1-4 is
extracted) and the recorded value is echoed, so a wrong-format answer no longer loops.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

NOVA = """NOVA groups
  1  Unprocessed / minimally processed: fresh, frozen or dried fruit and vegetables, plain meat,
     eggs, milk, plain grains, legumes, nuts, seeds.
  2  Processed culinary ingredients: oils, butter, lard, sugar, salt, flour, starches, vinegar, honey.
  3  Processed foods: canned/bottled vegetables and legumes, cured or smoked meats, salted nuts,
     cheese, fresh-baked bread, beer, wine, cider.
  4  Ultra-processed: soft drinks, packaged snacks, reconstituted meats, instant noodles,
     mass-produced bread and pastries, sweetened cereals, flavoured yoghurts, margarine,
     energy drinks, ready meals, fast-food items."""

DIGIT = re.compile(r"[^0-9]*([1-4])[^0-9]*")      # exactly one digit 1-4, anything else around it


def save(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Gold-sheet labelling helper")
    ap.add_argument("--file", required=True)
    args = ap.parse_args()
    path = Path(args.file)

    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    for c in ("nova_group", "notes"):
        if c not in df.columns:
            df[c] = ""
    total = len(df)
    print(NOVA)
    print(f"\n{path.name}: {total} foods, {int((df['nova_group'] != '').sum())} already labelled. "
          "Type the group number 1-4 and press Enter. Other keys: n=note, s=skip, b=back, ?=definitions, q=quit\n")

    todo = [i for i in df.index if df.at[i, "nova_group"] == ""]
    pos = 0
    while pos < len(todo):
        i = todo[pos]
        done = int((df["nova_group"] != "").sum())
        print(f"[{done}/{total} done]  {df.at[i, 'food_description']}")
        try:
            ans = input("  NOVA group (1-4, n, s, b, ?, q): ").strip().lower()
        except (KeyboardInterrupt, EOFError):      # Ctrl+C behaves like q
            print()
            break
        m = DIGIT.fullmatch(ans)
        if m:
            df.at[i, "nova_group"] = m.group(1)
            save(df, path)
            print(f"  recorded: {m.group(1)}")
            pos += 1
        elif ans == "n":
            df.at[i, "notes"] = input("  note: ").strip()
            save(df, path)
        elif ans == "s":
            pos += 1
        elif ans == "b":
            pos = max(0, pos - 1)
            if todo and df.at[todo[pos], "nova_group"] != "":
                df.at[todo[pos], "nova_group"] = ""
        elif ans == "?":
            print(NOVA)
        elif ans == "q":
            break
        else:
            print("  Please type one number: 1, 2, 3 or 4 (or n, s, b, ?, q).")

    save(df, path)
    left = int((df["nova_group"] == "").sum())
    print(f"\nSaved {path}. {total - left}/{total} labelled, {left} left.")


if __name__ == "__main__":
    main()