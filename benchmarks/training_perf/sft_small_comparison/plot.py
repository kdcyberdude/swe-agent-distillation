"""Reuse scientific CSV/figure exporters with small-model labels and scopes."""
import argparse
import inspect
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sft_large_comparison import plot as shared
from sft_large_comparison.common import write


def export(reports,output):
    source=inspect.getsource(shared.plot)
    replacements=[('Unsloth packed QAT','Unsloth BF16'),('Optimized QAT','Optimized BF16'),
                  ('Gemma 4 31B QAT SFT','Gemma 4 E2B BF16 SFT')]
    for before,after in replacements:
        if source.count(before)!=1:raise ValueError('Figure label seam changed')
        source=source.replace(before,after,1)
    namespace=dict(vars(shared));exec(compile(source,str(__file__)+':small_labels','exec'),namespace)
    original_plot=shared.plot
    shared.plot=namespace['plot']
    try:
        shared.export(reports,output)
    finally:
        shared.plot=original_plot
    averages=json.loads((output/'averages.json').read_text())
    averages.update(schema='gemma4_e2b_bf16_sft_hardware_baseline_v1',
        shared_recipe='Same Gemma4 E2B BF16 weights, six original natural32K Open-SWE documents and masks, '
        'q/v r32 alpha64 initialized from the exact native tensors, six DDP replicas/global batch6, '
        'token-mean response CE, native softcapped chunk128 head, BF16 AdamW1e-5/default wd.01/clip1 FP64 norm; '
        'full warmup then reset and900 continuous seconds per arm.',
        runtime_difference='Native maintained BMM/global-cache7/local FlashAttention/frozen RMSNorm/MLP1024 '
        'versus isolated Unsloth loader/PEFT/gradient checkpointing. Actual versions retained in rank receipts. '
        'Stock attention is screened before admission; any compatibility changes are declared in the arm plan.',
        optimized_quality_limit='The unchanged BMM recipe has prior operation and17-update held-out NLL pilot evidence. '
        'This hardware comparison does not establish convergence or equal task quality.',
        mfu_scope='Algorithmic useful matrix estimate relative to dense BF16 peaks; whole-update timing includes '
        'communication and waits. Uniform point estimates and conservative containment bounds are retained.')
    write(output/'averages.json',averages)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reports',type=Path,nargs=2);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();export([json.loads(p.read_text()) for p in a.reports],a.output)
