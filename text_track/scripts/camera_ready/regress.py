"""Tokenization-vs-correctness regression (paper, Results), with the submitted proxy and native tokenizers.

correct ~ z(log tau) + log(n_EN) + C(source) + C(model) + C(condition), logit, SEs clustered by item, over the
available primary-condition (A_EE/A_II/A_IE/A_EI) reasoning records of the regraded runs, where
tau = Ilokano / English question tokens. 'cl100k' reproduces the submitted analysis; 'native' uses o200k_base
for GPT-5.2 rows and the Qwen tokenizer (see stats.py) for both Qwen models' rows.
"""
import json, numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import OUT, RUNS
from stats import ds, qwen_native

def frame(mode, c_ee=None, c_ii=None):
    if mode == 'native':
        qen, qilo = qwen_native(c_ee, c_ii)
    rows = []
    for mk, path in RUNS.items():
        for l in open(path):
            r = json.loads(l)
            if r['stage'] != 'reason' or r['condition_key'] not in ('A_EE', 'A_II', 'A_IE', 'A_EI'):
                continue
            i = r['item_id']
            if mode == 'cl100k': en, ilo = ds[i]['question_en_cl100k'], ds[i]['question_ilo_cl100k']
            elif mk == 'gpt_5_2': en, ilo = ds[i]['question_en_o200k'], ds[i]['question_ilo_o200k']
            else: en, ilo = qen[i], qilo[i]
            rows.append(dict(item=i, source=r['source'], model=mk, cond=r['condition_key'],
                             correct=int(bool(r['is_correct'])), log_tau=np.log(ilo / en), log_en=np.log(en)))
    df = pd.DataFrame(rows)
    df['z'] = (df.log_tau - df.log_tau.mean()) / df.log_tau.std()
    return df

def fit(df):
    m = smf.logit('correct ~ z + log_en + C(source) + C(model) + C(cond)', df).fit(
        disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(df.item)[0]})
    b = m.params['z']; lo, hi = m.conf_int().loc['z']
    return f'n={len(df)} coef={b:.4f} OR={np.exp(b):.3f} 95% CI [{np.exp(lo):.3f}, {np.exp(hi):.3f}] p={m.pvalues["z"]:.4f}'

if __name__ == '__main__':
    print('cl100k_base for all models (submitted):', fit(frame('cl100k')))
    for c_ee, c_ii in [(154, 209), (159, 214), (164, 219)]:
        print(f'native tokenizers, Qwen template {c_ee}/{c_ii}:', fit(frame('native', c_ee, c_ii)))
