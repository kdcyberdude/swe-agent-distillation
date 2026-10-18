"""Complete current-size VJP bracket; only excluded QK short partials use FP16.

Primal, full dP/dQ/dK/dV, external score/softmax state, P/dS and per-head casts
remain native. Original FP32/quality gates follow only a material timing win.
"""
import inspect

import small_sft_gradient_layout_probe as parent
from small_sft_score_activity_probe import rewrite as bracket
from small_sft_score_activity import replace


def rewrite(source):
    return replace(bracket(source),[
        ('import small_sft_score_activity as activity','import small_sft_qk_replay_half as activity'),
        ('activity-vjp.py','half-qk-vjp.py'),
        ("('activity',changed)","('half_qk',changed)"),
    ])


if __name__ == '__main__':
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)),__file__+':probe','exec'),scope)
    scope['main']()
