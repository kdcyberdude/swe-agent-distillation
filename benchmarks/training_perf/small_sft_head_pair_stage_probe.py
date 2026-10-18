"""Unprofiled host/current-stream stage timing; diagnostic, not throughput."""
import gc
import inspect

import small_sft_head_pair_gc_v2_probe as observer

parent = observer.parent


def rewrite(source):
    changed = observer.rewrite(source)
    edits = [
        ('from small_sft_head_pair_batched import HeadPair',
         'from small_sft_head_pair_stage_timing import HeadPair'),
        ('report=dict(GC_diagnostic=True,',
         'report=dict(stage_timing_diagnostic=True,GC_diagnostic=True,'),
        ('gc_events=[];sample_windows=[]', 'gc_events=[];sample_windows=[];stage_samples=[]'),
        ('                    started=time.monotonic();begin.record()',
         '                    pair.timer.start_sample(begin,label,_)\n                    started=time.monotonic();begin.record()'),
        ('                    del result',
         '                    stage_samples.append(pair.timer.finish_sample())\n                    del result'),
        ("        report['sample_windows']=sample_windows",
         "        report['sample_windows']=sample_windows\n        report['stage_samples']=stage_samples"),
    ]
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact corrected passive diagnostic source required')
        changed = changed.replace(before, after, 1)
    return changed


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent), 'gc': gc, '__doc__': __doc__}
    exec(compile(source, __file__+':stages', 'exec'), scope)
    scope['main']()
