"""Diagnostic paired CPU/CUDA trace with GC timestamps; no performance claim."""
import gc
import inspect
import textwrap

import small_sft_head_pair_probe as parent


def rewrite(source):
    edits=[
        ('from small_sft_head_pair import HeadPair','from small_sft_head_pair_profile import HeadPair'),
        ('report=dict(rank=rank,','report=dict(diagnostic_timing=True,rank=rank,'),
        ('                result=execute(implementation)',
         "                with torch.profiler.record_function(label+'/sample_'+str(_)):\n                    result=execute(implementation)"),
    ]
    changed=source
    for before,after in edits:
        if changed.count(before)!=1:raise ValueError('Exact original timing probe required')
        changed=changed.replace(before,after,1)
    begin=changed.index('        for label,implementation in ')
    end=changed.index("        report['allocator']=",begin)
    block=changed[begin:end]
    prefix='''        gc_events=[]
        def collect_gc(phase,info):
            gc_events.append(dict(phase=phase,monotonic_ns=time.monotonic_ns(),**info))
        gc.callbacks.append(collect_gc)
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=False,profile_memory=False,with_stack=False) as profiler:
                anchor_before=time.monotonic_ns()
                with torch.profiler.record_function('diagnostic.host_clock_anchor'):pass
                anchor_after=time.monotonic_ns()
'''
    suffix='''            profiler.export_chrome_trace(str(args.output/f'rank{rank}.trace.json'))
        finally:
            gc.callbacks.remove(collect_gc)
        report['gc_events']=gc_events
        report['clock_anchor']=dict(before_ns=anchor_before,after_ns=anchor_after)
        report['scope']='Observed Torchprofiler diagnostic; no performance promotion. '+report['scope']
'''
    changed=changed[:begin]+prefix+textwrap.indent(block,'        ')+suffix+changed[end:]
    before='\n    dist.barrier(group=host_group);dist.destroy_process_group()\n'
    after='\n    dist.barrier(group=host_group)\n    if rank==0:assert sum(p.stat().st_size for p in args.output.glob("*"))<=2**30\n    dist.destroy_process_group()\n'
    if changed.count(before)!=1:raise ValueError('Exact final inactive-rank handshake required')
    return changed.replace(before,after,1)


if __name__ == '__main__':
    source=rewrite(inspect.getsource(parent.main))
    scope={**vars(parent),'gc':gc,'__doc__':__doc__}
    exec(compile(source,__file__+':profile','exec'),scope)
    scope['main']()
