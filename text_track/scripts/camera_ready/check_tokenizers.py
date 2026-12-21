"""Which tokenizer does each model actually use? (Reviewer 1, W3)

GPT-5.2: if o200k_base is its tokenizer, the API-reported prompt tokens minus the o200k count of the
question is one constant per condition (the fixed system prompt plus chat formatting). The same check
with cl100k_base (the proxy used in the submission) is shown for contrast.
Qwen3.6-27B and Qwen-SEA-LION: if they share a tokenizer and chat template, vLLM reports identical
prompt counts for identical requests.
"""
import collections, json
from common import OUT, RUNS

recs = [json.loads(l) for l in open(RUNS['gpt_5_2'])]
cnt = [json.loads(l) for l in open(OUT / 'gpt_counts.jsonl')]
print('GPT-5.2: API prompt tokens minus question tokens, per condition and stage')
for cond, stage in [('A_EE', 'reason'), ('A_II', 'reason'), ('A_E0', 'direct'), ('A_I0', 'direct'),
                    ('A_IE', 'translate'), ('A_EI', 'translate')]:
    for enc in ('o200k', 'cl100k'):
        offs = collections.Counter(r['input_tokens'] - c[f'original_input_{enc}'] for r, c in zip(recs, cnt)
                                   if r['condition_key'] == cond and r['stage'] == stage and r['input_tokens'])
        n = sum(offs.values()); top, k = offs.most_common(1)[0]
        print(f'  {cond} {stage:9s} {enc:6s} distinct offsets={len(offs):3d}  modal={top} ({k / n:.1%} of {n})')

def prompt_counts(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        out[(r['item_id'], r['condition_key'], r['stage'])] = (r['original_input'], r['input_tokens'])
    return out
q, s = prompt_counts(RUNS['qwen']), prompt_counts(RUNS['sealion'])
# Only calls whose input text is identical for both models (pivot reasoning calls see each model's own translation).
pairs = [(q[k][1], s[k][1]) for k in q if k in s and q[k][0] == s[k][0] and q[k][1] and s[k][1]]
same = sum(a == b for a, b in pairs)
print(f'Qwen3.6-27B vs Qwen-SEA-LION: identical prompt counts on {same} of {len(pairs)} calls with identical input text')
