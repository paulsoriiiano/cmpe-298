"""Language of each rationale, by a function-word heuristic (Reviewer 2, point 3).

Each rationale is reduced to lowercase words (LaTeX, math and the <answer> tag removed; hyphenated words
such as Ilokano 'ay-ayam' stay whole). Words are matched against three closed lists of frequent function
words chosen to be unambiguous between Ilokano, Tagalog and English; shared or ambiguous forms ('a', 'no',
'na', 'pero', 'tayo', 'kami') are left out. A rationale is labelled with the language holding at least 80%
of its matched function words, 'mixed' otherwise, and 'too short' with fewer than 5 matches.

Limitation: the lists cannot see Tagalog content words inside otherwise Ilokano sentences (for example
'sasakyan' for 'lugan'). audit_sample.csv is a sample for a native speaker to check the labels by hand.

Writes rationale_language.txt (counts per model and condition) and rationale_language_audit_sample.csv.
"""
import collections, csv, json, random, re
from common import OUT, RUNS, DISPLAY

ILO = set('ti iti dagiti kadagiti ken ket nga ni saan wenno ta kas isu daytoy dayta dagitoy dagita adda awan ngem '
          'tapno agingga kasta met pay laeng amin ngarud gapu ngamin kenkuana isuna dakami datayo kenni sadiay ditoy '
          'ania sumagmamano inton idi kalpasan sakbay unay'.split())
TGL = set('ang ng mga sa ay ito hindi siya ngunit dahil kaya lamang rin din naman kanyang nila natin namin '
          'iyon yung ganito ganoon paano bakit dito doon pagkatapos bago'.split())
ENG = set('the and of is are to in that this with for we it be which then therefore each from by was were has have '
          'not or an as at on these those there their so'.split())
NAMES = {'ilo': 'Ilokano', 'tgl': 'Tagalog', 'eng': 'English'}

def words(text):
    text = re.sub(r'<answer>.*?</answer>', ' ', text, flags=re.S)
    text = re.sub(r'\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)', ' ', text, flags=re.S)
    text = re.sub(r'\\[a-zA-Z]+', ' ', text)
    return re.findall(r"[a-zñ']+(?:-[a-zñ']+)*", text.lower())

def label(text):
    c = collections.Counter()
    for w in words(text or ''):
        if w in ILO: c['ilo'] += 1
        elif w in TGL: c['tgl'] += 1
        elif w in ENG: c['eng'] += 1
    n = sum(c.values())
    if n < 5:
        return 'too short', c
    top, k = c.most_common(1)[0]
    return (NAMES[top] if k / n >= 0.8 else 'mixed'), c

if __name__ == '__main__':
    random.seed(42)
    lines, sample = [], []
    for mk, path in RUNS.items():
        by_cond = collections.defaultdict(list)
        for l in open(path):
            r = json.loads(l)
            if r['stage'] != 'reason':
                continue
            text = r.get('generated_rationale') or r.get('raw_response') or ''
            lab, c = label(text)
            n = sum(c.values())
            by_cond[r['condition_key']].append(dict(
                model=DISPLAY[mk], condition=r['condition_key'], item_id=r['item_id'], label=lab,
                ilokano_words=c['ilo'], tagalog_words=c['tgl'], english_words=c['eng'],
                tagalog_share=round(c['tgl'] / n, 3) if n else 0.0, hit_token_cap=r['finish_reason'] == 'length',
                correct=bool(r['is_correct']), rationale=text))
        for cond in ('A_EE', 'A_II', 'A_IE', 'A_EI'):
            rows = by_cond[cond]; n = len(rows)
            labs = collections.Counter(x['label'] for x in rows)
            mixed = [x for x in rows if x['label'] == 'mixed']
            lines.append(f"{DISPLAY[mk]:14s} {cond}: n={n} " + ', '.join(f'{k} {v} ({v / n:.1%})' for k, v in labs.most_common())
                         + f" | >=20% Tagalog function words: {sum(x['tagalog_share'] >= 0.2 for x in rows)}"
                         + f" | mixed that hit the token cap: {sum(x['hit_token_cap'] for x in mixed)}/{len(mixed)}"
                         + f" | mixed with more English than Tagalog: {sum(x['english_words'] >= x['tagalog_words'] for x in mixed)}/{len(mixed)}")
            if cond in ('A_II', 'A_EI'):
                # Audit sample: every mixed / Tagalog-leaning / Tagalog rationale, plus 25 random 'Ilokano' ones (A_II).
                flagged = [x for x in rows if x['label'] in ('mixed', 'Tagalog', 'English') or x['tagalog_share'] >= 0.2]
                ilokano = [x for x in rows if x['label'] == 'Ilokano']
                sample += flagged + (random.sample(ilokano, 25) if cond == 'A_II' else [])
    (OUT / 'rationale_language.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    cols = ['model', 'condition', 'item_id', 'label', 'ilokano_words', 'tagalog_words', 'english_words', 'tagalog_share',
            'hit_token_cap', 'correct', 'auditor_label', 'auditor_notes', 'rationale']
    with open(OUT / 'rationale_language_audit_sample.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for x in sample:
            w.writerow({**x, 'auditor_label': '', 'auditor_notes': ''})
    print(f'audit sample: {len(sample)} rationales -> {OUT / "rationale_language_audit_sample.csv"}')
