"""Question inflation and output length with each model's own tokenizer (Reviewer 1, W3).

GPT-5.2 counts use o200k_base (confirmed by check_tokenizers.py). The two Qwen models share one tokenizer;
their counts come from what vLLM reported for each request:
  * output length = completion tokens, which is exactly what the 2,048-token cap counted;
  * question length = prompt tokens minus the fixed prompt template around the question. The template is
    159 tokens for A_EE and 214 for A_II (anchored on the pivot calls, where the reasoning prompt contains
    a saved translation whose length vLLM also reported). Rows for 158/213 and 160/215 show the sensitivity.
Replace qwen_native() with direct counts once the Qwen/Qwen3.6-27B tokenizer.json (rev 6a9e13b) is at hand.
"""
import json, statistics as st, collections
from common import OUT, RUNS, DISPLAY

ds = {json.loads(l)['id']: json.loads(l) for l in open(OUT / 'ds_counts.jsonl')}
QWEN_TEMPLATE = (159, 214)   # (A_EE, A_II) prompt-template tokens around the question

def qwen_native(c_ee=QWEN_TEMPLATE[0], c_ii=QWEN_TEMPLATE[1]):
    en, ilo = {}, {}
    for l in open(RUNS['qwen']):
        r = json.loads(l)
        if r['stage'] == 'reason' and r['input_tokens']:
            if r['condition_key'] == 'A_EE': en[r['item_id']] = r['input_tokens'] - c_ee
            if r['condition_key'] == 'A_II': ilo[r['item_id']] = r['input_tokens'] - c_ii
    return en, ilo

def summary(en, ilo):
    ids = sorted(set(en) & set(ilo)); E = [en[i] for i in ids]; I = [ilo[i] for i in ids]
    return f'n={len(ids)} mean EN={st.mean(E):.2f} mean ILO={st.mean(I):.2f} aggregate ILO/EN={sum(I) / sum(E):.3f}'

if __name__ == '__main__':
    print('Question tokens')
    print('  cl100k_base (submitted proxy):', summary({i: d['question_en_cl100k'] for i, d in ds.items()},
                                                    {i: d['question_ilo_cl100k'] for i, d in ds.items()}))
    print('  o200k_base (GPT-5.2):         ', summary({i: d['question_en_o200k'] for i, d in ds.items()},
                                                    {i: d['question_ilo_o200k'] for i, d in ds.items()}))
    for c in [(158, 213), QWEN_TEMPLATE, (160, 215)]:
        print(f'  Qwen tokenizer, template {c}:', summary(*qwen_native(*c)))
    print('Mean output tokens of reasoning calls (GPT-5.2: o200k of the visible response; Qwen: vLLM completion tokens)')
    gc = [json.loads(l) for l in open(OUT / 'gpt_counts.jsonl')]
    for mk, path in RUNS.items():
        L = collections.defaultdict(list)
        for k, l in enumerate(open(path)):
            r = json.loads(l)
            if r['stage'] != 'reason': continue
            v = gc[k]['raw_response_o200k'] if mk == 'gpt_5_2' else r['output_tokens']
            if v is not None: L[r['condition_key']].append(v)
        m = {c: st.mean(v) for c, v in L.items()}
        print(f"  {DISPLAY[mk]:14s} " + '  '.join(f'{c}={m[c]:.0f}' for c in ('A_EE', 'A_II', 'A_IE', 'A_EI'))
              + f"   A_II/A_IE={m['A_II'] / m['A_IE']:.2f}")
