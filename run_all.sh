#!/usr/bin/env bash
# UPF-NeuroCog v2.0: reproduce the analysis from the raw data, in dependency order.
# Run from the repository root (Git Bash, WSL, Linux or macOS) with the conda env active:
#   conda activate upf-neurocog-v2
#   bash run_all.sh
#
# Needs these files in place first (see DATA_AVAILABILITY.md for the sources):
#   data/brfss/LLCP2023.XPT                 BRFSS 2023 (the zip extracts with a trailing space in the name; rename it)
#   data/sdoh/SVI2022_US_county.csv         CDC SVI 2022, county level, CSV (manual download)
#   data/nhanes/nhanes_2019/*.XPT           NHANES 2017-March 2020 files (the NHANES step downloads missing ones)
#   data/gold_to_label.csv                  hand-labelled gold sample (nova_group filled in), for step 7
# Needs GROQ_API_KEY set for step 5 unless data/nova_classified.csv already exists.
set -euo pipefail
cd "$(dirname "$0")/analysis"

echo "=== 1. BRFSS 2023 stress-behaviour features ==="
python brfss_pipeline.py --skip_download --outdir ../data/brfss

echo "=== 2. SDOH equity layer (state-level SVI) ==="
python sdoh_equity.py --data_dir ../data/sdoh \
    --brfss_csv ../data/brfss/brfss_2023_stress_features.csv \
    --output ../data/sdoh_processed.csv --merged_output ../data/brfss_svi_merged.csv

echo "=== 3. NHANES cohort (adults, combined 2017-March 2020 release) ==="
python nhanes_pipeline.py --cycles 2019 --outdir ../data/nhanes

echo "=== 4. Unique NHANES foods for NOVA classification ==="
if [ ! -f ../data/nhanes/nhanes_2019/DRXFCD_P.XPT ]; then
    curl -L -A "Mozilla/5.0" -o ../data/nhanes/nhanes_2019/DRXFCD_P.XPT \
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DRXFCD.xpt"
fi
python nova_prepare_input.py

echo "=== 5. NOVA classification ==="
# Keyword baseline (for comparison only)
python nova_llm_classifier.py --input ../data/nova_input.csv --output ../data/nova_rule.csv \
    --backend rule --id_cols DR1IFDCD
# LLM classification used in the analysis (resumes from its checkpoint if interrupted)
if [ ! -f ../data/nova_classified.csv ]; then
    python nova_llm_classifier.py --input ../data/nova_input.csv --output ../data/nova_classified.csv \
        --backend openai --base_url https://api.groq.com/openai/v1 --api_key_env GROQ_API_KEY \
        --model openai/gpt-oss-120b --batch_size 20 --sleep 20 --reasoning_effort low --no_json_mode \
        --id_cols DR1IFDCD
else
    echo "  data/nova_classified.csv exists; skipping the LLM run"
fi

echo "=== 6. Add UPF energy share to the NHANES cohort ==="
python nhanes_pipeline.py --cycles 2019 --outdir ../data/nhanes --nova_csv ../data/nova_classified.csv

echo "=== 7. Classifier validation against the hand-labelled gold sample (single rater) ==="
python gold_agreement.py --rater1 ../data/gold_to_label.csv \
    --pred ../data/nova_classified.csv --pred_rule ../data/nova_rule.csv --min_upf_accuracy 0.85

echo "=== 8. Primary analysis: UPF energy share vs PHQ-9 fatigue / concentration ==="
python upf_fatigue_analysis.py --cohort ../data/nhanes/nhanes_2017_2020_merged.csv --tag final

echo "=== Done. Tables are in results/, figures in figures/. ==="
