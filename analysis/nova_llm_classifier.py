"""
nova_llm_classifier.py  —  UPF-NeuroCog v2.0
=============================================
NOVA 1-4 food classifier with three backends (--backend):
  openai : any OpenAI-COMPATIBLE chat API (OpenAI, Groq, Gemini, a local Ollama server...).
           Set the key in an environment variable (--api_key_env), the model with --model and,
           for non-OpenAI providers, the endpoint with --base_url.
  hf     : Mistral-7B-Instruct via HuggingFace transformers (local)
  rule   : keyword baseline (no API). A BASELINE ONLY: it defaults to NOVA 1 for any
           food without a keyword, so it under-counts ultra-processed food.

Input : CSV with a 'food_description' column, plus optional ID columns that are
        carried through to the output (e.g. DR1IFDCD, the NHANES food code).
Output: [id cols], food_description, nova_group, confidence, rationale, backend, model, method
        method = 'llm' | 'rule' | 'rule_fallback' (the LLM reply could not be parsed)

Cost / rate-limit control: foods are de-duplicated by description, checkpointed after every
batch to <output stem>.<backend>[-<model>].labels.csv, and an interrupted run resumes from that
file (rows that failed with an API error are retried). Use --sample N to test on N random foods.
--batch_size K sends K foods per request, which cuts the number of requests (and the repeated
prompt tokens) by about K: needed for free tiers with tight per-minute / per-day limits.

Usage
-----
  # rule baseline
  python nova_llm_classifier.py --input ../data/nova_input.csv --output ../data/nova_rule.csv \\
         --backend rule --id_cols DR1IFDCD
  # OpenAI
  python nova_llm_classifier.py --input ../data/nova_input.csv --output ../data/nova_test.csv \\
         --backend openai --model gpt-4o-mini --id_cols DR1IFDCD --sample 50
  # Groq free tier (PowerShell:  $env:GROQ_API_KEY = "gsk_...")
  python nova_llm_classifier.py --input ../data/nova_input.csv --output ../data/nova_test.csv \\
         --backend openai --base_url https://api.groq.com/openai/v1 --api_key_env GROQ_API_KEY \\
         --model <MODEL_ID_FROM_GROQ_CONSOLE> --batch_size 20 --sleep 5 --id_cols DR1IFDCD --sample 100
  # local Ollama (ollama serve; ollama pull <model>)
  python nova_llm_classifier.py ... --backend openai --base_url http://localhost:11434/v1 \\
         --api_key_env OLLAMA_API_KEY --model <ollama model name> --batch_size 10

Changes vs previous version
---------------------------
  1. --base_url and --api_key_env: works with any OpenAI-compatible provider (free tiers).
  2. --batch_size: several foods per request (compact system prompt with all 15 examples).
  3. Resume bug fixed: rows that ended in an API error were treated as done and never retried.
  4. 'model' column records which model produced each label; the checkpoint file name includes
     the model so labels from different models are never mixed in one file.
  5. Daily-quota errors stop the run cleanly (progress is saved); per-minute limits back off.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

# ─────────────────────────────────────────────────────────────
# NOVA classification reference (Monteiro et al., 2019)
# ─────────────────────────────────────────────────────────────
NOVA_DEFINITIONS = {
    1: "Unprocessed or minimally processed foods: fresh/frozen/dried fruits, "
       "vegetables, plain meats, eggs, milk, plain grains, legumes, nuts, seeds.",
    2: "Processed culinary ingredients: oils, butter, lard, sugar, salt, flour, "
       "starches, vinegar, honey — used in cooking but not eaten alone.",
    3: "Processed foods: canned/bottled vegetables & legumes, cured/smoked meats, "
       "salted nuts, cheese, freshly baked bread, beer, wine, cider.",
    4: "Ultra-processed foods (UPF): carbonated drinks, packaged snacks, "
       "reconstituted meat products, instant noodles, mass-produced bread/pastries, "
       "breakfast cereals with sugar, flavoured yoghurts, margarine, energy drinks, "
       "ready meals, fast-food items.",
}

# (food, group, one-line rationale). Balanced across all four groups.
FEW_SHOT_EXAMPLES = [
    ("Fresh apple",                      1, "Whole fruit, no processing."),
    ("Plain whole milk",                 1, "Milk with no additives."),
    ("Frozen mixed vegetables no sauce", 1, "Frozen vegetables only."),
    ("Olive oil",                        2, "Culinary ingredient extracted from a food."),
    ("White sugar",                      2, "Culinary ingredient used to season or cook."),
    ("Wheat flour",                      2, "Milled culinary ingredient."),
    ("Canned black beans in water",      3, "Legumes preserved with salt in water."),
    ("Smoked salmon",                    3, "Fish preserved by smoking and salting."),
    ("Cheddar cheese",                   3, "Processed from milk with salt and fermentation."),
    ("Sourdough bread artisan bakery",   3, "Simple bread made from flour, water, salt, yeast."),
    ("Coca-Cola regular",                4, "Carbonated soft drink with additives."),
    ("Lay's potato chips",               4, "Packaged snack with flavourings."),
    ("Oreo cookies",                     4, "Industrial formulation of refined ingredients."),
    ("Instant ramen noodles",            4, "Industrial instant product with additives."),
    ("Nature Valley granola bar",        4, "Packaged bar with sweeteners and additives."),
]

_DEFS = "\n".join(f"  Group {k}: {v}" for k, v in NOVA_DEFINITIONS.items())

SYSTEM_PROMPT = """You are a precise nutritional scientist specialising in the NOVA food classification system.
Classify each food item into exactly one NOVA group (1, 2, 3, or 4).

NOVA groups:
{defs}

Return ONLY a JSON object: {{"nova_group": <int 1-4>, "confidence": <float 0-1>, "rationale": "<one sentence>"}}
No other text.""".format(defs=_DEFS)

_EXAMPLES_COMPACT = "\n".join(f'  "{f}" -> {g}' for f, g, _ in FEW_SHOT_EXAMPLES)

SYSTEM_PROMPT_BATCH = """You are a precise nutritional scientist specialising in the NOVA food classification system.
Classify each numbered food item into exactly one NOVA group (1, 2, 3, or 4).

NOVA groups:
{defs}

Examples:
{examples}

You will receive a JSON list of objects {{"id": <int>, "food": "<description>"}}.
Return ONLY a JSON object: {{"results": [{{"id": <int>, "nova_group": <int 1-4>, "confidence": <float 0-1>}}, ...]}}
with exactly one entry per input id. No other text.""".format(defs=_DEFS, examples=_EXAMPLES_COMPACT)

# ─────────────────────────────────────────────────────────────
# Rule-based baseline (no API)
# ─────────────────────────────────────────────────────────────
_NOVA4_KEYWORDS = re.compile(
    r"chip|crisp|soda|cola|pepsi|sprite|fanta|energy drink|red bull|soft drink|"
    r"fruit drink|sports drink|oreo|dorito|cheeto|pringle|instant|ready.meal|fast.food|"
    r"nugget|hot dog|frankfurter|margarine|flavou?r(ed)?|artificial|"
    r"breakfast cereal|granola bar|protein bar|candy|gummy|lollipop|"
    r"ice cream|gelato|frozen yogurt|milkshake|whipped cream spray|"
    r"packaged bread|wonder bread|bimbo|hostess|"
    r"ramen|cup.noodle|sweetened|diet soda|diet coke|"
    r"pizza|cookie|cake|brownie|doughnut|donut|pop.?tart|hamburger|cheeseburger",
    re.I,
)
_NOVA3_KEYWORDS = re.compile(
    r"canned|smoked|cured|salted nut|cheese|beer|wine|cider|"
    r"artisan bread|sourdough|preserved|pickled|fermented|"
    r"deli meat|\bham\b|bacon|sausage|salami|pepperoni",
    re.I,
)
_NOVA2_KEYWORDS = re.compile(
    r"\boil\b|butter|lard|\bsugar\b|\bsalt\b|flour|starch|vinegar|"
    r"honey|syrup|\bcream\b|condensed milk",
    re.I,
)


def rule_based_classify(food: str) -> dict:
    """Keyword baseline. Anything without a marker is assumed NOVA 1 (low confidence)."""
    f = food.lower()
    if _NOVA4_KEYWORDS.search(f):
        return {"nova_group": 4, "confidence": 0.80, "rationale": "Keyword match: UPF marker detected.",
                "method": "rule"}
    if _NOVA3_KEYWORDS.search(f):
        return {"nova_group": 3, "confidence": 0.75, "rationale": "Keyword match: processed food marker.",
                "method": "rule"}
    if _NOVA2_KEYWORDS.search(f):
        return {"nova_group": 2, "confidence": 0.78, "rationale": "Keyword match: culinary ingredient.",
                "method": "rule"}
    return {"nova_group": 1, "confidence": 0.70,
            "rationale": "No processing marker found; assumed minimally processed.", "method": "rule"}


# ─────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────
def _parse_reply(raw: str):
    """Return a validated dict from a model reply, or None if it is unusable."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group())
        group = int(obj["nova_group"])
    except (ValueError, KeyError, TypeError):
        return None
    if group not in (1, 2, 3, 4):
        return None
    try:
        conf = float(obj.get("confidence"))
    except (TypeError, ValueError):
        conf = None
    return {"nova_group": group, "confidence": conf,
            "rationale": str(obj.get("rationale", ""))[:300], "method": "llm"}


def _parse_batch_reply(raw: str, n: int) -> dict:
    """Return {id: validated dict} for the ids (1..n) the model answered usably."""
    m = re.search(r"\{.*\}|\[.*\]", raw or "", re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group())
    except ValueError:
        return {}
    items = obj.get("results") if isinstance(obj, dict) else obj
    out = {}
    for it in items or []:
        try:
            i, g = int(it["id"]), int(it["nova_group"])
        except (KeyError, ValueError, TypeError):
            continue
        if 1 <= i <= n and g in (1, 2, 3, 4) and i not in out:
            try:
                conf = float(it.get("confidence"))
            except (TypeError, ValueError):
                conf = None
            out[i] = {"nova_group": g, "confidence": conf, "rationale": "", "method": "llm"}
    return out


def _fallback(food: str) -> dict:
    res = rule_based_classify(food)
    res["method"] = "rule_fallback"
    return res


API_OPTS = {"reasoning_effort": None, "json_mode": True, "max_tokens": None}
_ERR_SHOWN = [0]


def _chat_kwargs(model: str, messages: list, default_max_tokens: int) -> dict:
    kw = dict(model=model, messages=messages, temperature=0,
              max_tokens=API_OPTS["max_tokens"] or default_max_tokens)
    if API_OPTS["json_mode"]:
        kw["response_format"] = {"type": "json_object"}
    if API_OPTS["reasoning_effort"]:
        kw["extra_body"] = {"reasoning_effort": API_OPTS["reasoning_effort"]}
    return kw


def _is_json_failure(e: Exception) -> bool:
    low = str(e).lower()
    return "validate json" in low or "failed_generation" in low


def _report_error(e: Exception):
    """Show the first few API errors in full (including the provider's error body)."""
    if _ERR_SHOWN[0] < 3:
        _ERR_SHOWN[0] += 1
        body = getattr(e, "body", None)
        print(f"  [api error] {type(e).__name__}: {str(e)[:200]}")
        if body:
            print(f"  [api error body] {str(body)[:600]}")


_FATAL = ("invalid_api_key", "Incorrect API key", "insufficient_quota", "exceeded your current quota",
          "model_not_found", "does not exist", "decommissioned")
_DAILY = ("per day", "tokens per day", "requests per day", "daily")


def _handle_api_error(e: Exception, attempt: int):
    """Print once, stop cleanly on fatal / daily-quota errors, otherwise back off."""
    msg = str(e)
    if attempt == 0:
        _report_error(e)
    low = msg.lower()
    if any(k.lower() in low for k in _FATAL) or getattr(e, "status_code", None) in (401, 403, 404):
        raise SystemExit(f"Stopping (fix this, then rerun; progress is saved): "
                         f"{type(e).__name__}: {msg[:300]}")
    if "rate" in low and any(k in low for k in _DAILY):
        raise SystemExit(f"Daily quota reached; progress is saved. Rerun later to resume: {msg[:300]}")
    time.sleep(min(3 * 2 ** attempt, 60))


# ─────────────────────────────────────────────────────────────
# OpenAI-compatible backend
# ─────────────────────────────────────────────────────────────
def openai_classify(food: str, client, model: str, retries: int = 6) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex, grp, why in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": f'Food: "{ex}"'})
        messages.append({"role": "assistant", "content": json.dumps(
            {"nova_group": grp, "confidence": 0.95, "rationale": why})})
    messages.append({"role": "user", "content": f'Food: "{food}"'})

    last_err = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                **_chat_kwargs(model, messages, 1000 if API_OPTS["reasoning_effort"] else 120))
            parsed = _parse_reply(resp.choices[0].message.content)
            return parsed if parsed else _fallback(food)
        except Exception as e:
            last_err = e
            if _is_json_failure(e):          # deterministic: retrying the same request will not help
                _report_error(e)
                return _fallback(food)
            _handle_api_error(e, attempt)
    return {"nova_group": None, "confidence": None, "rationale": f"error: {last_err}"[:300],
            "method": "error"}


def openai_classify_batch(foods: list, client, model: str, retries: int = 6) -> list:
    """Classify several foods in one request. Items the model skips or garbles fall back to the
    rule baseline and are marked method='rule_fallback' (so the share can be reported)."""
    payload = json.dumps([{"id": i, "food": f} for i, f in enumerate(foods, 1)], ensure_ascii=False)
    messages = [{"role": "system", "content": SYSTEM_PROMPT_BATCH},
                {"role": "user", "content": payload}]
    last_err = None
    for attempt in range(retries):
        try:
            default_tokens = 40 * len(foods) + (1500 if API_OPTS["reasoning_effort"] else 100)
            resp = client.chat.completions.create(**_chat_kwargs(model, messages, default_tokens))
            got = _parse_batch_reply(resp.choices[0].message.content, len(foods))
            return [got.get(i) or _fallback(f) for i, f in enumerate(foods, 1)]
        except Exception as e:
            last_err = e
            if _is_json_failure(e):          # model output was not valid JSON: split the batch
                _report_error(e)
                if len(foods) > 1:
                    mid = len(foods) // 2
                    return (openai_classify_batch(foods[:mid], client, model, retries)
                            + openai_classify_batch(foods[mid:], client, model, retries))
                return [_fallback(foods[0])]
            _handle_api_error(e, attempt)
    err = {"nova_group": None, "confidence": None, "rationale": f"error: {last_err}"[:300],
           "method": "error"}
    return [dict(err) for _ in foods]


# ─────────────────────────────────────────────────────────────
# HuggingFace backend (Mistral-7B-Instruct)
# ─────────────────────────────────────────────────────────────
def hf_classify(food: str, pipeline_fn) -> dict:
    prompt = f"[INST] {SYSTEM_PROMPT}\n\nFood: \"{food}\" [/INST]"
    out = pipeline_fn(prompt, max_new_tokens=120, do_sample=False)[0]["generated_text"]
    parsed = _parse_reply(out[len(prompt):].strip())
    return parsed if parsed else _fallback(food)


# ─────────────────────────────────────────────────────────────
# Classify unique foods with checkpoint / resume
# ─────────────────────────────────────────────────────────────
LABEL_COLS = ["food_description", "nova_group", "confidence", "rationale", "backend", "model", "method"]


def classify_unique(foods: list, backend: str, model: str, checkpoint: Path, sleep: float = 0.05,
                    batch_size: int = 1, client=None, base_url: str = None,
                    api_key_env: str = "OPENAI_API_KEY") -> pd.DataFrame:
    rows, seen = [], set()
    if checkpoint.exists():
        prev = pd.read_csv(checkpoint)
        n_prev = len(prev)
        prev = prev[prev["method"].ne("error") & prev["nova_group"].notna()]   # retry failures
        rows = prev.to_dict("records")
        seen = set(prev["food_description"].astype(str))
        print(f"  [resume] {len(seen):,} foods already classified in {checkpoint.name}"
              + (f" ({n_prev - len(prev)} failed rows will be retried)" if n_prev > len(prev) else ""))

    todo = [f for f in foods if f not in seen]
    label_model = model if backend == "openai" else ("mistral-7b-instruct-v0.2" if backend == "hf" else "keywords")
    print(f"  {len(todo):,} foods to classify with '{backend}'"
          + (f" ({model}, batch_size={batch_size})" if backend == "openai" else ""))

    if backend == "openai":
        if client is None:
            from openai import OpenAI
            assert api_key_env in os.environ, f"Set the {api_key_env} environment variable first"
            client = OpenAI(api_key=os.environ[api_key_env], base_url=base_url)
        classify_fn = lambda f: openai_classify(f, client, model)
    elif backend == "hf":
        from transformers import pipeline as hf_pipeline
        pipe = hf_pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.2",
                           device_map="auto")
        classify_fn = lambda f: hf_classify(f, pipe)
        batch_size = 1
    else:
        classify_fn = rule_based_classify
        batch_size = 1
    if backend != "openai":
        batch_size = 1

    def save():
        pd.DataFrame(rows).reindex(columns=LABEL_COLS).to_csv(checkpoint, index=False)

    done = 0
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        try:
            if backend == "openai" and batch_size > 1:
                results = openai_classify_batch(chunk, client, model)
            else:
                results = [classify_fn(f) for f in chunk]
        except SystemExit:
            save()          # keep everything classified so far, then stop
            raise
        for food, res in zip(chunk, results):
            res = dict(res)
            res["food_description"], res["backend"], res["model"] = food, backend, label_model
            rows.append(res)
        done += len(chunk)
        if (start // batch_size + 1) % max(1, 25 // batch_size) == 0:
            save()
            print(f"  ... {done:,}/{len(todo):,}")
        if backend in ("openai", "hf") and sleep:
            time.sleep(sleep)
    save()
    return pd.DataFrame(rows).reindex(columns=LABEL_COLS)


# ─────────────────────────────────────────────────────────────
# Evaluation helper
# ─────────────────────────────────────────────────────────────
def evaluate_classifier(pred_df: pd.DataFrame, ground_truth_csv: str) -> dict:
    """Compare against a manual gold-standard CSV with columns: food_description, nova_group."""
    gt = (pd.read_csv(ground_truth_csv).rename(columns={"nova_group": "nova_true"})
            .drop_duplicates("food_description"))
    merged = (pred_df.drop_duplicates("food_description")
                     .merge(gt[["food_description", "nova_true"]], on="food_description", how="inner"))
    acc = (merged["nova_group"] == merged["nova_true"]).mean()
    upf_acc = ((merged["nova_group"] == 4) == (merged["nova_true"] == 4)).mean()
    print(f"Evaluated on {len(merged):,} foods")
    print(f"Overall accuracy (4 classes) : {acc:.3f}")
    print(f"UPF (group 4) vs not accuracy: {upf_acc:.3f}")
    print(merged.groupby(["nova_true", "nova_group"]).size().unstack(fill_value=0))
    return {"accuracy": acc, "upf_accuracy": upf_acc, "n": len(merged)}


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="NOVA Food Classifier — UPF-NeuroCog v2.0")
    ap.add_argument("--input", required=True, help="CSV with a 'food_description' column")
    ap.add_argument("--output", required=True, help="Output CSV path")
    ap.add_argument("--backend", default="rule", choices=["openai", "hf", "rule"])
    ap.add_argument("--model", default="gpt-4o-mini", help="Model name for the openai backend")
    ap.add_argument("--base_url", default=None,
                    help="OpenAI-compatible endpoint (e.g. https://api.groq.com/openai/v1)")
    ap.add_argument("--api_key_env", default="OPENAI_API_KEY",
                    help="Environment variable holding the API key (e.g. GROQ_API_KEY)")
    ap.add_argument("--batch_size", type=int, default=1,
                    help="Foods per request (openai backend); 10-25 for free tiers")
    ap.add_argument("--sleep", type=float, default=0.05, help="Seconds to wait between requests")
    ap.add_argument("--reasoning_effort", default=None, choices=["low", "medium", "high"],
                    help="For reasoning models (e.g. openai/gpt-oss-*): use 'low' so reasoning "
                         "does not use up the reply budget")
    ap.add_argument("--max_tokens", type=int, default=None, help="Override the reply token limit")
    ap.add_argument("--no_json_mode", action="store_true",
                    help="Do not request response_format=json_object (the parser extracts JSON anyway)")
    ap.add_argument("--id_cols", default="", help="Comma-separated ID columns to carry through "
                                                 "(e.g. DR1IFDCD)")
    ap.add_argument("--sample", type=int, default=None,
                    help="Classify only N random unique foods (for a cheap test run)")
    ap.add_argument("--eval", default=None, help="Optional gold-standard CSV for evaluation")
    args = ap.parse_args()
    API_OPTS.update(reasoning_effort=args.reasoning_effort, max_tokens=args.max_tokens,
                    json_mode=not args.no_json_mode)

    df = pd.read_csv(args.input)
    assert "food_description" in df.columns, "Input CSV must have a 'food_description' column"
    id_cols = [c.strip() for c in args.id_cols.split(",") if c.strip()]
    for c in id_cols:
        assert c in df.columns, f"ID column {c!r} not in input"

    df["food_description"] = df["food_description"].astype(str).str.strip()
    df = df[df["food_description"].ne("") & df["food_description"].ne("nan")]
    unique = df["food_description"].drop_duplicates().tolist()
    print(f"[nova_classifier] {len(df):,} rows, {len(unique):,} unique descriptions")

    if args.sample:
        unique = pd.Series(unique).sample(min(args.sample, len(unique)), random_state=42).tolist()
        df = df[df["food_description"].isin(unique)]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tag = args.backend
    if args.backend == "openai":
        tag += "-" + re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    checkpoint = out_path.with_name(f"{out_path.stem}.{tag}.labels.csv")

    labels = classify_unique(unique, args.backend, args.model, checkpoint, sleep=args.sleep,
                             batch_size=args.batch_size, base_url=args.base_url,
                             api_key_env=args.api_key_env)
    labels["nova_group"] = pd.to_numeric(labels["nova_group"], errors="coerce").astype("Int64")

    out = df[id_cols + ["food_description"]].merge(labels, on="food_description", how="left")
    out.to_csv(out_path, index=False)

    print(f"[nova_classifier] Saved -> {out_path}")
    print("\nNOVA group counts (unique descriptions):")
    print(labels["nova_group"].value_counts(dropna=False).sort_index().rename("count").to_string())
    print("\nMethod counts:")
    print(labels["method"].value_counts(dropna=False).to_string())
    if (labels["method"] != "llm").any() and args.backend != "rule":
        share = (labels["method"] != "llm").mean()
        print(f"\n[note] {100 * share:.1f}% of labels did not come from the LLM "
              f"(rule_fallback / error). Report this share; rerun to retry errors.")
    if args.eval:
        evaluate_classifier(labels, args.eval)


if __name__ == "__main__":
    main()