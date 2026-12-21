"""Dump the evaluation system prompts so their token counts can be compared with the API's prompt counts."""
import importlib.util, json
from common import HERE, OUT

spec = importlib.util.spec_from_file_location('conditions', HERE.parent / 'evaluate' / 'conditions.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
NAMES = ['PROMPT_A_EE', 'PROMPT_A_II', 'PROMPT_A_E0', 'PROMPT_A_I0', 'TRANSLATE_ILO_TO_EN_SYSTEM',
         'TRANSLATE_EN_TO_ILO_SYSTEM', 'REASON_EN_FROM_TRANSLATION_SYSTEM', 'REASON_ILO_FROM_TRANSLATION_SYSTEM']
with open(OUT / 'prompts.jsonl', 'w') as f:
    for n in NAMES:
        f.write(json.dumps({'id': n, 'text': getattr(m, n)}) + '\n')
