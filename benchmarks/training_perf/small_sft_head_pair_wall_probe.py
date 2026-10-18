"""Complete paired wall time with device completion and no timing events."""
import inspect

import small_sft_head_pair_probe as parent

EDITS = [
    ('from small_sft_head_pair import HeadPair',
     'from small_sft_head_pair_batched import HeadPair'),
    ('report=dict(rank=rank,', 'report=dict(wall_only_timing=True,rank=rank,'),
    ('                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]\n', ''),
    ('                started=time.monotonic();begin.record()', '                started=time.monotonic()'),
    ('                end.record();end.synchronize();torch.cuda.synchronize()',
     '                torch.cuda.synchronize()'),
    ('                samples.append(dict(wall_seconds=time.monotonic()-started,event_seconds=begin.elapsed_time(end)/1000))',
     '                samples.append(dict(wall_seconds=time.monotonic()-started))'),
]


def rewrite(source):
    for before, after in EDITS:
        if source.count(before) != 1:
            raise ValueError('Exact original paired timing source required')
        source = source.replace(before, after, 1)
    return source


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(source, __file__+':wall_only', 'exec'), scope)
    scope['main']()
