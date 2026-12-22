# Camera-ready re-analyses (ICSC 2027)

Checks added after review. Each one reads the regraded runs in `text_track/results_regraded/` and the data in
`text_track/data/`; no model is re-queried. Run everything with `./run_all.sh` (Node 18+, Python 3.10+ with
numpy, pandas and statsmodels). Outputs go to `text_track/results_regraded/camera_ready/`.

| Script | Reviewer point | What it checks |
|---|---|---|
| `check_tokenizers.py` | R1 W3 | GPT-5.2's tokenizer is o200k_base: API prompt tokens minus the o200k question count is one constant per condition on every call (cl100k_base, the proxy used in the submission, does not give a constant). Both Qwen models report identical prompt counts, so they share a tokenizer. |
| `stats.py` | R1 W3 | Question inflation and output length with each model's own tokenizer. |
| `regress.py` | R1 W3 | Refits the tokenization-vs-correctness regression with native tokenizers. |
| `generation_checks.py` | R2 points 1 and 3 | Every Qwen output without an answer is an output that hit the 2,048-token cap. GPT-5.2's completion tokens exceed its visible text by 0–12 tokens (3 on 94% of calls), so it produced no hidden reasoning. |
| `langcheck.py` | R2 point 3 | Function-word check of each rationale's language (Ilokano / Tagalog / English / mixed). Writes `rationale_language.txt` and `rationale_language_audit_sample.csv`, a 240-rationale sample with blank `auditor_label` and `auditor_notes` columns for a native speaker to confirm or correct the automatic labels. **Confirmed by a native Ilokano speaker**, whose labels on the 240-rationale sample matched the automatic ones. |
| `audit_chain.py` | R2 point 2 | One audit count chain (280 audited, 231 clean, 49 problem items, 15 edited before release, 34 unchanged), the gaps with the 34 excluded, and the transfer penalty on the 231 clean and 49 problem items. |
| `tok.mjs`, `prompts.py` | helpers | Token counting (js-tiktoken bundles the cl100k_base and o200k_base ranks, so nothing is downloaded) and a dump of the system prompts. |

Qwen question lengths are vLLM's prompt counts minus the fixed prompt template (159 tokens for A_EE, 214 for
A_II). `regress.py` shows the result does not depend on that choice within ±5 tokens. Swap in direct counts
once the `Qwen/Qwen3.6-27B` `tokenizer.json` (revision 6a9e13b) is available.
