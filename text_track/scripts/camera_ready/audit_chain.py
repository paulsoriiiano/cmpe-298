"""One consistent audit count chain and its sensitivity check (Reviewer 2, point 2).

280 audited items -> audit-clean (no flag, no note, naturalness >= 3) vs problem items (any flag, a note,
naturalness <= 2, or no score). A problem item is 'unchanged' when its Ilokano question and answer are
byte-identical in the audit sheet and the released dataset.jsonl. Prints the chain and the language gap
(A_EE - A_II) with the unchanged problem items excluded.
"""
import collections, csv, json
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
for mk, path in RUNS.items():
    acc = collections.defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        if r['stage'] == 'reason' and r['condition_key'] in ('A_EE', 'A_II'):
            acc[r['condition_key']][r['item_id']] = bool(r['is_correct'])
    gap = lambda S: 100 * (sum(acc['A_EE'][i] for i in S) - sum(acc['A_II'][i] for i in S)) / len(S)
    keep = [i for i in ds if i not in unchanged]
    print(f'{DISPLAY[mk]:14s} gap all {gap(list(ds)):.1f} | excluding unchanged problem items {gap(keep):.1f} (n={len(keep)})')
