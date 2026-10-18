"""Seven full-VJP bracket samples; only SM120 head grouping changes to four.

Original sparse-score/full dP/dQ/dK/dV and FP32 prefix accumulation/per-head
BF16 casts remain. Native differences are a screen, without FP32 qualification
or model, quality, sustained and MFU credit.
"""
import inspect

import small_sft_gradient_layout_probe as parent
from small_sft_score_activity_probe import rewrite as activity_probe
from small_sft_score_activity import replace


def rewrite(source):
    return replace(activity_probe(source), [
        ('import small_sft_score_activity as activity','import small_sft_sm120_heads as activity'),
        ('activity-vjp.py','heads-vjp.py'),
        ("('activity',changed)","('heads4',changed)"),
    ])


if __name__ == '__main__':
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)),__file__+':probe','exec'),scope)
    scope['main']()
