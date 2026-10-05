# Text Track — Ilokano Reasoning Evaluation

Code, data and results for **"Tracing LLM Failures in Ilokano Problem Solving"** (Soriano, Prasad, Agumbe Suresh).
The study asks *where* LLM accuracy is lost when the same reasoning problems are posed in Ilokano: while understanding the input, while transferring it to another language, or while reasoning and generating text in Ilokano.

> The protocol is called the **staged translate–reason (STR)** protocol in the paper. Earlier drafts and some code comments call it "TRT".

## At a glance

| | |
|---|---|
| Benchmark | 1,000 paired English–Ilokano items (GSM8K, BIG-Bench Hard, MMLU) |
| Models | GPT-5.2, Qwen3.6-27B, Qwen-SEA-LION-v4.5-27B-IT |
| Conditions | 4 reasoning conditions (+ 2 direct-answer controls on a 300-item subset) |
| Frozen versions | dataset `dataset_conference_v1.1` · protocol `protocol_v2` · prompts `prompt_v2` · grader `evaluator_v6` |
| Main outputs | `results/` (as run), `results_regraded/` (corrected grader), `data/analysis.md` |

## Quick start

```bash
# from the repository root (Python >= 3.13)
uv sync

# 1. recompute grades with the corrected grader (no model calls)
python text_track/scripts/regrade.py --repo text_track --out-dir text_track/results_regraded

# 2. summary tables, paired tests, tokenization (writes data/analysis.md and data/analysis.json)
python text_track/scripts/analyze.py --results-dir text_track/results_regraded

# 3. the additional analyses reported in the paper (writes JSON files to paper_out/)
python text_track/scripts/paper_analysis.py --repo text_track --regraded text_track/results_regraded --out text_track/paper_out
python text_track/scripts/robustness.py     --repo text_track --regraded text_track/results_regraded --out text_track/paper_out
```

Steps 1–3 only read the stored results and need no API keys (`analyze.py` needs network access once, for `tiktoken` to download its encoding). Running new model evaluations is described under [Running the evaluation](#running-the-evaluation).

## Dataset

1,000 English questions, each with an Ilokano translation and a language-agnostic canonical answer.

| Source | Items | Type |
|---|---:|---|
| GSM8K | 400 | Arithmetic word problems |
| BBH logical deduction (5 objects) | 250 | Ordering puzzles |
| BBH causal judgement | 50 | Yes/No causal attribution |
| MMLU conceptual physics | 174 | Multiple choice |
| MMLU formal logic | 126 | Multiple choice |

- **Files:** `data/dataset.jsonl` (fields `id, source, question_en, answer_en, question_ilo, answer_ilo, canonical_answer`), `data/dataset_manifest.json` (version, item counts, SHA-256), `data/stratified_subset_300.json` (fixed subset for the direct-answer controls).
- **Do not regenerate** the dataset; it is frozen (`scripts/collect_dataset.py` is the legacy sampling script, seed 42).
- **Translation:** Ilokano questions were machine-translated with Claude Sonnet 4.5 (`scripts/translate.py`, temperature 0.2).
- **Audit:** a single reviewer audited a random sample of 280 items (`data/audit_sheet.csv`, summary in `data/audit_summary.md`): Tagalog interference 7.1%, lexical hallucination 5.7%, linguistic drift 1.8%, focus-system errors 0%, mean naturalness 4.04/5. About 35 items were corrected afterwards. **28 audited items that carry a flag (or naturalness ≤ 2) have unchanged text** in the final dataset; the paper reports sensitivity analyses for this (see [Known limitations](#known-limitations)).

## Evaluation protocol

Full specification: [`PROTOCOL.md`](PROTOCOL.md). Summary:

| Condition | Question | Calls | Rationale language |
|---|---|---|---|
| `A_EE` | English | reason | English (reference) |
| `A_II` | Ilokano | reason | Ilokano (native) |
| `A_IE` | Ilokano | translate to English → reason | English (pivot) |
| `A_EI` | English | translate to Ilokano → reason | Ilokano (reverse pivot) |
| `A_E0`, `A_I0` | English / Ilokano | direct answer, no rationale | — (300-item subset) |

In the pivot conditions the translation is saved, and the reasoning call runs in a **fresh context that sees only the saved translation**. Each model translates for itself.

- **Answers** are standardized per source (integer, choice letter, or YES/NO) and graded by exact match on the final `<answer>` tag (`scripts/evaluate/grading.py`).
- Truncated, looping, refused and answer-less outputs count as incorrect; a model-caused translation failure counts as an incorrect pivot outcome. Format compliance is recorded separately from correctness.

## Models and settings

| Model key | Model | Access |
|---|---|---|
| `gpt_5_2` | GPT-5.2 (`gpt-5.2-2025-12-11`) | OpenAI API (temperature not supported; reasoning effort not set) |
| `qwen_3_6_27b` | Qwen3.6-27B | vLLM on an HPC endpoint, bf16, greedy, thinking disabled |
| `qwen_sealion_v4_5_27b_it` | Qwen-SEA-LION-v4.5-27B-IT | same |

All models: 2,048-token output cap, no seeds, no repetition penalty in requests (server-side defaults were not recorded). `MODEL_REGISTRY` also lists `claude_sonnet_4_6` and `llama_3_8b` from an earlier study; they are **not** used for the results in the paper. Exact settings per run are in each run's `*.manifest.json`.

## Repository layout

```
text_track/
├── PROTOCOL.md                  # experimental protocol (conditions, schema, prompts, statistics)
├── data/
│   ├── dataset.jsonl            # frozen benchmark (dataset_conference_v1.1)
│   ├── dataset_manifest.json    # version, counts, SHA-256
│   ├── stratified_subset_300.json
│   ├── audit_sheet.csv, audit_summary.md
│   ├── eval_runs/               # raw run outputs + manifests (incl. smoke/repair runs)
│   ├── analysis.md, analysis.json   # output of scripts/analyze.py
│   └── evaluation_results.jsonl, unrecoverable_failures.json, ilokano_reasoning_benchmark_raw.json
│                                # legacy files from the earlier three-pass study (not used in the paper)
├── results/                     # per-model results exactly as run (graded with evaluator_v5)
├── results_regraded/            # same records re-graded with evaluator_v6
│   ├── *_regraded.jsonl
│   ├── REGRADE_CHANGELOG.md     # every record whose grading changed, and why
│   └── regrade_changes.csv
└── scripts/
    ├── evaluate/                # evaluation harness (python -m evaluate), grader, storage, tests
    ├── regrade.py               # offline regrade with the current grader
    ├── analyze.py               # summary statistics, paired tests, failure rates, tokenization
    ├── paper_analysis.py        # item-level degradation, localization, domain tests, regional comparison
    ├── robustness.py            # translation-quality sensitivity checks + native-speaker review list
    ├── translate.py, collect_dataset.py, add_canonical_answer.py, generate_stratified_subset.py
    ├── generate_annotation_template.py   # sheets for human error annotation (not yet done)
    ├── inspect_repetition_scores.py, convert.py
    └── analyze_old.py           # previous version of analyze.py, kept for reference
```

## Running the evaluation

Run from `text_track/scripts/` (the harness is the `evaluate` package):

```bash
cd text_track/scripts
python -m evaluate --models gpt_5_2 --limit 5                      # smoke test
python -m evaluate --models gpt_5_2 --run-id my-run-v1              # full run
python -m evaluate --models qwen_3_6_27b --conditions A_EE A_II     # subset of conditions
```

Options: `--limit`, `--run-id`, `--item-ids`, `--conditions`, `--models`. Output goes to `data/eval_runs/<run_id>.jsonl` with a settings manifest. Restarting under the same `--run-id` resumes the run; the harness refuses to resume if the settings differ from the recorded manifest.

Environment variables (`.env`):

| Variable | Used for |
|---|---|
| `OPENAI_API_KEY` | GPT-5.2 |
| `HPC_VLLM_BASE_URL`, `HPC_VLLM_API_KEY` | Qwen models served with vLLM (required for them; they are excluded from the default roster) |
| `HPC_HF_REPO`, `HPC_MODEL_REVISION`, `HPC_CHECKPOINT_COMMIT_SHA`, `HPC_TOKENIZER_REPO`, `HPC_CONTEXT_LENGTH`, `HPC_THINKING_MODE`, `HPC_PRECISION`, `HPC_VLLM_VERSION`, `HPC_FLASHINFER_SAMPLER` | optional overrides recorded in the run manifest |
| `ANTHROPIC_API_KEY` | `translate.py` |
| `HF_TOKEN` | legacy Hugging Face-router models |

## Re-grading (evaluator_v5 → evaluator_v6)

The grader was corrected after results were inspected. The change was made offline from the stored raw responses; **no model was re-queried** and the original files in `results/` are untouched.

| Rule | Problem in v5 | v6 behaviour |
|---|---|---|
| R1 | Repetition heuristic marked normally finished, answered responses (e.g. truth tables) as loops | applies only to truncated or answer-less outputs |
| R2 | Refusal regex matched phrases such as "I cannot assume" inside reasoning | applies only when no answer was produced |
| R3 | Answers such as `60%` were scored invalid | graded on their value, flagged non-compliant |

107 records changed (83 correctness flips, 24 label-only). The original grader reproduces every stored grade from the raw responses (0 mismatches). Details: `results_regraded/REGRADE_CHANGELOG.md`. Reproduce with `scripts/regrade.py` (add `--original-grading <path to the v5 grading.py>` to repeat the validation).

## Analysis scripts

- **`analyze.py`** — accuracy with Wilson CIs, the four paired contrasts (exact McNemar, bootstrap CIs), recovery/regression counts, domain breakdowns, failure rates, translation-stage completion, and token statistics under a shared `cl100k_base` tokenizer. **Without `--results-dir` it reads the as-run (evaluator_v5) results**; pass `--results-dir text_track/results_regraded` for the corrected numbers. Requires network access the first time `tiktoken` downloads its encoding.
- **`paper_analysis.py`** — the additional analyses in the paper: item-level degradation and its causes, stage-wise failure localization (intrinsic / generation / numeric / faithful translation), domain results and heterogeneity test, SEA-LION vs. Qwen comparison, translation fidelity (chrF), tokenization regression. Runs in well under a minute.
- **`robustness.py`** — sensitivity checks for translation quality (audited-clean subset; outcome-selected exclusion) and `review_list.csv`, the items a native speaker should review.

Extra Python packages for `paper_analysis.py` / `robustness.py` (not in `pyproject.toml`): `scipy`, `statsmodels`, `sacrebleu`.

## Main results (evaluator_v6, accuracy %, n = 1,000)

| Model | `A_EE` | `A_II` | `A_IE` | `A_EI` | Language gap (`A_EE−A_II`) | Pivot recovery (`A_IE−A_II`) | Pivot penalty (`A_EE−A_IE`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-5.2 | 94.4 | 83.6 | 86.3 | 86.4 | 10.8 | 2.7 | 8.1 |
| Qwen3.6-27B | 94.9 | 68.9 | 81.9 | 49.0 | 26.0 | 13.0 | 13.0 |
| Qwen-SEA-LION-27B | 95.3 | 73.8 | 82.3 | 55.0 | 21.5 | 8.5 | 13.0 |

Failed translations count as incorrect (end-to-end). See the paper for confidence intervals, tests, and the item-level analysis. Headline findings:

- English pivoting closes only 25% / 50% / 40% of the gap; no model returns to English accuracy.
- For the two Qwen models most pivot recoveries are native outputs that never produced an answer (loops or truncation), not corrected wrong answers; GPT-5.2 always answers and loses accuracy through wrong answers in both transfer directions.
- Regional post-training (SEA-LION) improves Ilokano generation stability but not comprehension; token inflation (≈1.84× under `cl100k_base`) is only weakly associated with correctness.

## Tests

```bash
python -m pytest text_track/scripts/evaluate/tests
```

The grading and analysis tests pass (67 tests). In a network-restricted environment some tokenizer and run tests failed independently of the grader; run the suite on your own machine before relying on it.

## Known limitations

- **Machine-translated items.** The Ilokano text is Claude-generated and partly audited by one reviewer. On the 252 audited items without an unresolved flag the language gap is 12.3 / 27.4 / 21.4 points (vs. 10.8 / 26.0 / 21.5 on all items), so the audit-detected errors do not explain the gap. `robustness.py` writes the list of items that still need native-speaker review.
- **Decoding and budget.** Open models were decoded greedily with no repetition penalty, and all models share a 2,048-token cap. Some loops may be a decoding artifact, and the cap disadvantages Ilokano (≈1.8× the tokens).
- **Single run per cell, three models, one language**; public benchmarks, so contamination is possible.
- **No human error taxonomy yet.** Translation fidelity and language compliance were checked automatically only; `generate_annotation_template.py` produces the sheets for human annotation.
- Known provenance gaps are listed in `PROTOCOL.md` §7.

## AI-use disclosure

Parts of this repository were developed with AI assistance: Claude (Anthropic; **TODO: model/version**) was used to write `scripts/regrade.py`, `scripts/paper_analysis.py`, `scripts/robustness.py`, the `evaluator_v6` changes to `grading.py`, `storage.py` and `tests/test_grading.py`, and to draft the paper text. **TODO: list any other AI-assisted code** (for example the evaluation harness, `analyze.py`, annotation tooling). The authors ran all experiments and are responsible for the code and results.

## Authors and credits

Paul Junver Soriano, Tanisha Prasad (analysis pipeline `analyze.py` and its tests), and Dr. Mahima Agumbe Suresh, San José State University.

## Citation and license

```bibtex
@misc{soriano2026ilokano,
  author = {Soriano, Paul Junver and Prasad, Tanisha and Suresh, Mahima Agumbe},
  title  = {Tracing {LLM} Failures in {Ilokano} Problem Solving: Code and Results},
  howpublished = {GitHub repository, \url{https://github.com/paulsoriiiano/cmpe-298/tree/main/text_track}},
  year   = {2026}
}
```

**License: TODO** (no license file in the repository yet). The benchmark is derived from GSM8K, BIG-Bench Hard and MMLU; their own licenses apply to the English source items.
