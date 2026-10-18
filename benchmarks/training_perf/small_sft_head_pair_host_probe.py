"""Host-only stage timing after GPU markers suppressed the slow mode."""
import gc
import inspect

import small_sft_head_pair_stage_probe as observer

parent = observer.parent


def rewrite(source):
    changed = observer.rewrite(source)
    for before, after in [
        ('from small_sft_head_pair_stage_timing import HeadPair',
         'from small_sft_head_pair_host_timing import HeadPair'),
        ('report=dict(stage_timing_diagnostic=True,',
         'report=dict(host_stage_timing_diagnostic=True,stage_timing_diagnostic=True,'),
    ]:
        if changed.count(before) != 1:
            raise ValueError('Exact stage diagnostic source required')
        changed = changed.replace(before, after, 1)
    return changed


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), 'gc': gc, '__doc__': __doc__}
    exec(compile(source, __file__+':host_stages', 'exec'), scope)
    scope['main']()
