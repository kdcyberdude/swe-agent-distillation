"""Unprofiled original batched cost screen with passive host-GC timestamps."""
import gc
import inspect
import textwrap

import small_sft_head_pair_probe as parent


def rewrite(source):
    edits = [
        ('from small_sft_head_pair import HeadPair', 'from small_sft_head_pair_batched import HeadPair'),
        ('report=dict(rank=rank,', 'report=dict(GC_diagnostic=True,rank=rank,'),
        ('                started=time.monotonic();begin.record()',
         '                started=time.monotonic();begin.record()\n                sample_start_ns=time.monotonic_ns()'),
        ('                del result',
         "                sample_windows.append(dict(case=label,sample=_,start_ns=sample_start_ns,end_ns=time.monotonic_ns()))\n                del result"),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact unprofiled paired timing source required')
        changed = changed.replace(before, after, 1)
    begin = changed.index('        for label,implementation in ')
    end = changed.index("        report['allocator']=", begin)
    block = changed[begin:end]
    prefix = '''        gc_events=[];sample_windows=[]
        assert gc.isenabled()
        report['GC_threshold']=gc.get_threshold()
        report['GC_count_before']=gc.get_count()
        def collect_gc(phase,info):
            gc_events.append(dict(phase=phase,monotonic_ns=time.monotonic_ns(),**info))
        gc.callbacks.append(collect_gc)
        try:
'''
    suffix = '''        finally:
            gc.callbacks.remove(collect_gc)
        report['gc_events']=gc_events
        report['sample_windows']=sample_windows
        report['GC_count_after']=gc.get_count()
'''
    return changed[:begin]+prefix+textwrap.indent(block, '    ')+suffix+changed[end:]


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), 'gc': gc, '__doc__': __doc__}
    exec(compile(source, __file__+':GC', 'exec'), scope)
    scope['main']()
