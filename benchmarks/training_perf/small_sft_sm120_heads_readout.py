"""Close the SM120-only head4 screen with the unchanged material-cost gates."""
import inspect

import small_sft_score_activity_readout as parent
from small_sft_score_activity import replace


if __name__ == '__main__':
    source = replace(inspect.getsource(parent.main), [
        ('small-sft70-score-activity-screen-20261017-v1','small-sft70-SM120-head4-screen-20261017-v1'),
        ('score-activity-screen-v1','SM120-head4-screen-v1'),
        ('score_activity_screen_closed_v1.json','SM120_head4_screen_closed_v1.json'),
        ('for device in (0,2):','for device in (0,):'),
        ("assert report['candidate']['activity_prepass']","assert report['candidate']['SM120_head4_query2048']"),
        ("assert report['candidate']['group_heads'] == report['current']['group_heads'] == (1 if device == 0 else 4)",
         "assert report['candidate']['group_heads'] == 4 and report['current']['group_heads'] == 1"),
    ])
    assert source.count("'activity'") == 4
    source = source.replace("'activity'","'heads4'")
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':readout','exec'),scope)
    scope['main']()
