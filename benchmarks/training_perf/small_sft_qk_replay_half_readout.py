"""Close QK-only partial precision cost with unchanged material-cost gates."""
import inspect

import small_sft_score_activity_readout as parent
from small_sft_score_activity import replace


if __name__ == '__main__':
    source = replace(inspect.getsource(parent.main),[
        ('small-sft70-score-activity-screen-20261017-v1','small-sft70-qk-replay-half-dense-20261018-v3'),
        ('score-activity-screen-v1','qk-replay-half-dense-v3'),
        ('score_activity_screen_closed_v1.json','qk_replay_half_dense_closed_v3.json'),
        ("['activity_prepass']","['excluded_QK_short_FP16_partials']"),
    ])
    if source.count("'activity'") != 4:
        raise ValueError('Exact original cost comparisons required')
    source = source.replace("'activity'","'half_qk'")
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':readout','exec'),scope)
    scope['main']()
