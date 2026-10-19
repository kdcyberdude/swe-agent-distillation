"""Passive GC windows derived from the original measured wall-time endpoints."""
import inspect

import small_sft_head_pair_gc_probe as observer

parent = observer.parent


def rewrite(source):
    changed = observer.rewrite(source)
    for before, after in [
        ('sample_start_ns=time.monotonic_ns()', 'sample_start_ns=round(started*1e9)'),
        ('end_ns=time.monotonic_ns()', "end_ns=round((started+samples[-1]['wall_seconds'])*1e9)"),
    ]:
        if changed.count(before) != 1:
            raise ValueError('Exact passive-GC observer source required')
        changed = changed.replace(before, after, 1)
    return changed


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), 'gc': observer.gc, '__doc__': __doc__}
    exec(compile(source, __file__+':GC', 'exec'), scope)
    scope['main']()
