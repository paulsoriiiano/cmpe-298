"""Shared paths for the camera-ready re-analyses. Everything resolves relative to the repository."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT_TRACK = HERE.parent.parent
DATA = TEXT_TRACK / 'data'
REGRADED = TEXT_TRACK / 'results_regraded'
OUT = REGRADED / 'camera_ready'          # outputs and intermediate token counts land here
OUT.mkdir(exist_ok=True)

RUNS = {  # model key -> regraded run file (evaluator_v6; the numbers reported in the paper)
    'gpt_5_2': REGRADED / 'full-gpt-5-2-evaluator-v1_regraded.jsonl',
    'qwen': REGRADED / 'full-qwen36-evaluator-v5_regraded.jsonl',
    'sealion': REGRADED / 'full-sealion-evaluator-v5_regraded.jsonl',
}
DISPLAY = {'gpt_5_2': 'GPT-5.2', 'qwen': 'Qwen3.6-27B', 'sealion': 'Qwen-SEA-LION'}
