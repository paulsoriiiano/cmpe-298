#!/usr/bin/env bash
# Rebuild every camera-ready re-analysis output from the regraded runs. No model is re-queried.
# Needs Node 18+ and Python 3.10+ with numpy, pandas and statsmodels.
set -euo pipefail
cd "$(dirname "$0")"
OUT=../../results_regraded/camera_ready
mkdir -p "$OUT"
[ -d node_modules ] || npm install --silent
node tok.mjs ../../data/dataset.jsonl "$OUT/ds_counts.jsonl" question_en,question_ilo
node tok.mjs ../../results_regraded/full-gpt-5-2-evaluator-v1_regraded.jsonl "$OUT/gpt_counts.jsonl" original_input,raw_response
python3 prompts.py
node tok.mjs "$OUT/prompts.jsonl" "$OUT/prompt_counts.jsonl" text
python3 check_tokenizers.py   | tee "$OUT/check_tokenizers.txt"
python3 generation_checks.py  | tee "$OUT/generation_checks.txt"
python3 stats.py              | tee "$OUT/native_token_stats.txt"
python3 regress.py            | tee "$OUT/regression_native.txt"
python3 audit_chain.py        | tee "$OUT/audit_chain.txt"
python3 langcheck.py          # writes rationale_language.txt and the auditor sample
