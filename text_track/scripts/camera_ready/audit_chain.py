"""One consistent audit count chain and its sensitivity check (Reviewer 2, point 2).

280 audited items -> audit-clean (no flag, no note, naturalness >= 3) vs problem items (any flag, a note,
naturalness <= 2, or no score). A problem item is 'unchanged' when its Ilokano question and answer are
byte-identical in the audit sheet and the released dataset.jsonl. Prints the chain, the language gap
(A_EE - A_II) with the unchanged problem items excluded, and the transfer penalty (A_EE - A_IE) on all items,
on the audit-clean items (10,000-sample bootstrap 95% CI) and on the problem items (Reviewer 2, point 2).
"""
import collections, csv, json, random
from common import DATA, RUNS, DISPLAY

rows = list(csv.DictReader(open(DATA / 'audit_sheet.csv', encoding='utf-8')))
ds = {d['id']: d for d in (json.loads(l) for l in open(DATA / 'dataset.jsonl', encoding='utf-8'))}
FLAGS = ['audit_metadata.linguistic_drift', 'audit_metadata.tagalog_interference',
         'audit_metadata.focus_system_error', 'audit_metadata.lexical_hallucination']
audited = [r for r in rows if r['id'].strip() in ds]

def naturalness(r):
    v = (r.get('audit_metadata.naturalness_score') or '').strip()
    return int(float(v)) if v else None

def problem(r):
    n = naturalness(r)
    return (any((r.get(k) or '').strip() == '1' for k in FLAGS)
            or bool((r.get('audit_metadata.researcher_notes') or '').strip()) or n is None or n < 3)

prob = [r for r in audited if problem(r)]
unchanged = {r['id'].strip() for r in prob
             if r['question_ilo'] == ds[r['id'].strip()]['question_ilo']
             and r.get('answer_ilo', '') == ds[r['id'].strip()].get('answer_ilo', '')}
print(f'audited {len(audited)} | clean {len(audited) - len(prob)} | problem {len(prob)} | '
      f'edited before release {len(prob) - len(unchanged)} | unchanged {len(unchanged)}')
clean = [r['id'].strip() for r in audited if not problem(r)]
problem_ids = [r['id'].strip() for r in prob]
for mk, path in RUNS.items():
    acc = collections.defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        if r['stage'] == 'reason' and r['condition_key'] in ('A_EE', 'A_II', 'A_IE'):
            acc[r['condition_key']][r['item_id']] = int(bool(r['is_correct']))
    diff = lambda S, a, b: 100 * (sum(acc[a].get(i, 0) for i in S) - sum(acc[b].get(i, 0) for i in S)) / len(S)
    keep = [i for i in ds if i not in unchanged]
    print(f"{DISPLAY[mk]:14s} gap all {diff(list(ds), 'A_EE', 'A_II'):.1f} | excluding unchanged problem items "
          f"{diff(keep, 'A_EE', 'A_II'):.1f} (n={len(keep)})")
    rng = random.Random(0)
    boot = sorted(diff([rng.choice(clean) for _ in clean], 'A_EE', 'A_IE') for _ in range(10000))
    print(f"{'':14s} transfer penalty all {diff(list(ds), 'A_EE', 'A_IE'):.1f} | audit-clean {diff(clean, 'A_EE', 'A_IE'):.1f} "
          f"[{boot[249]:.1f}, {boot[9749]:.1f}] (n={len(clean)}) | problem items {diff(problem_ids, 'A_EE', 'A_IE'):.1f} (n={len(problem_ids)})")
