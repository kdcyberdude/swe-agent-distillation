"""Sixty-three complete wall samples per case to resolve the paired bimodality."""
import inspect

import small_sft_head_pair_wall_probe as wall

parent = wall.parent
EDITS = wall.EDITS+[
    ('for _ in range(7):', 'for _ in range(63):'),
    ('for i in range(7)]', 'for i in range(63)]'),
    ('report=dict(wall_only_timing=True,',
     'report=dict(wall_repeat_samples=63,wall_only_timing=True,'),
]


def rewrite(source):
    for before, after in EDITS:
        if source.count(before) != 1:
            raise ValueError('Exact complete wall-only sample source required')
        source = source.replace(before, after, 1)
    return source


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(source, __file__+':repeat63', 'exec'), scope)
    scope['main']()
