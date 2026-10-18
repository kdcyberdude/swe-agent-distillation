"""Bounded complete-VJP screen; only excluded QK uses short FP16 partials."""
import inspect

import small_sft_score_activity_run as parent
from small_sft_score_activity import replace


if __name__ == '__main__':
    source = replace(inspect.getsource(parent),[
        ('small_sft_score_activity_probe.py','small_sft_qk_replay_half_probe.py'),
        ("['activity_prepass']","['excluded_QK_short_FP16_partials']"),
        ("{'control_before','activity','control_after'}","{'control_before','half_qk','control_after'}"),
        ('Activity VJP screen failed:','QK-only FP16 VJP screen failed:'),
    ])
    scope = {**vars(parent),'__name__':'__main__','__file__':__file__,'__doc__':__doc__}
    exec(compile(source,__file__+':controller','exec'),scope)
