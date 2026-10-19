"""Fixed63-sample wall cost with SFT-like lazy initialization and batched P2P."""
import inspect

import small_sft_head_pair_wall_repeat_probe as repeated

parent = repeated.parent
EDITS = repeated.EDITS+[
    ("dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(seconds=120))",
     "dist.init_process_group('nccl',timeout=timedelta(seconds=120))"),
    ('report=dict(wall_repeat_samples=63,',
     "report=dict(group_initialization='lazy_like_SFT',wall_repeat_samples=63,"),
]


def rewrite(source):
    for before, after in EDITS:
        if source.count(before) != 1:
            raise ValueError('Exact repeated wall-cost source required')
        source = source.replace(before, after, 1)
    return source


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(source, __file__+':lazy_batched', 'exec'), scope)
    scope['main']()
