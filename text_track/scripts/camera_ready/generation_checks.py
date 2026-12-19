"""Two facts about generation that the reviewers asked about (Reviewer 2, points 1 and 3).

1. For each model and condition, are the outputs without an extractable answer the same outputs that
   stopped at the 2,048-token cap (finish_reason == 'length')?
2. GPT-5.2's hidden reasoning: the API's completion tokens include any hidden reasoning tokens, so
   completion tokens minus the o200k count of the visible response bounds the hidden reasoning.
"""
import collections, json
from common import OUT, RUNS, DISPLAY

print('No-answer outputs vs outputs that hit the 2,048-token cap (reasoning calls)')
for mk, path in RUNS.items():
    for cond in ('A_EE', 'A_II', 'A_IE', 'A_EI'):
        noans, capped, n = set(), set(), 0
        for l in open(path):
            r = json.loads(l)
            if r['stage'] != 'reason' or r['condition_key'] != cond:
                continue
            n += 1
            if not r.get('extracted_answer'): noans.add(r['item_id'])
            if r['finish_reason'] == 'length': capped.add(r['item_id'])
        print(f'  {DISPLAY[mk]:14s} {cond}: n={n:4d} no answer={len(noans):3d} capped={len(capped):3d} '
              f'both={len(noans & capped):3d} no-answer-but-not-capped={len(noans - capped)} capped-but-answered={len(capped - noans)}')

recs = [json.loads(l) for l in open(RUNS['gpt_5_2'])]
cnt = [json.loads(l) for l in open(OUT / 'gpt_counts.jsonl')]
gap = collections.Counter(r['output_tokens'] - c['raw_response_o200k'] for r, c in zip(recs, cnt)
                          if r['output_tokens'] is not None and c['raw_response_o200k'] is not None)
n = sum(gap.values())
print(f'GPT-5.2 completion tokens minus visible o200k tokens over {n} calls: '
      f'min={min(gap)} max={max(gap)}; exactly 3 on {gap[3] / n:.1%}; distribution {sorted(gap.items())}')
