"""Original unprofiled complete cost screen for the reusable-marker candidate."""
import inspect

import small_sft_head_pair_probe as parent


def rewrite(source):
    for before, after in [
        ('from small_sft_head_pair import HeadPair',
         'from small_sft_head_pair_marker import HeadPair'),
        ('report=dict(rank=rank,', 'report=dict(marker_candidate=True,rank=rank,'),
    ]:
        if source.count(before) != 1:
            raise ValueError('Exact original unprofiled cost source required')
        source = source.replace(before, after, 1)
    return source


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(source, __file__+':marker', 'exec'), scope)
    scope['main']()
