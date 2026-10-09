"""Optional first-eight native-call CUDA/CPU trace; whole request stays unchanged."""
import os
from pathlib import Path

import grpo31_ACTING_observer_profile_resume_20261009 as timing


def install():
    timing.install()
    import native_current_head_capture_v1 as head
    mode=head._manifest['acting_observer_profile_mode']
    if mode!='ranges':
        return
    import torch
    profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA],record_shapes=False,
        with_stack=False,profile_memory=False)
    observed=head.observe_native_call
    state=dict(started=False,stopped=False,native_calls=0)
    def profiled(original,sampler,logits,batch):
        active=getattr(sampler,'_grpo_current_head_requests',{})
        external=any(request in active for request in batch.req_ids)
        if external and not state['started']:
            profiler.start();state['started']=True
        if external and state['native_calls']==8 and not state['stopped']:
            profiler.stop();state['stopped']=True
        result=observed(original,sampler,logits,batch)
        if external:state['native_calls']+=1
        return result
    head.observe_native_call=profiled
    import vllm30_v2_resident_hook_v5 as resident
    terminal=resident.after_request_finished
    def finished(runner,request):
        result=terminal(runner,request)
        if not state['started']:
            return result
        if not state['stopped']:
            profiler.stop();state['stopped']=True
        events=len(profiler.events())
        if events>40000:
            head.source.save(head._artifact/('ACTING-observer-profiler-event-cap-'+str(os.getpid())+'.json'),dict(
                schema='ACTING_first8_profiler_event_cap_failure_v1',event_count=events,
                maximum_events=40000,native_calls=state['native_calls'],trace_exported=False,
                original_native_terminal_and_witnesses_retained=True))
            raise ValueError('Retain first profiler event-cap failure')
        path=head._artifact/('ACTING-observer-trace-'+str(os.getpid())+'.json')
        if path.exists():raise ValueError('Create-only bounded trace')
        profiler.export_chrome_trace(str(path))
        head.source.save(head._artifact/('ACTING-observer-profiler-'+str(os.getpid())+'.json'),dict(
            schema='ACTING_first8_native_call_trace_v1',native_calls=state['native_calls'],
            traced_native_calls=min(state['native_calls'],8),event_count=events,
            maximum_events=40000,trace_bytes=path.stat().st_size,
            trace_sha256=timing.sha(path),profiler_may_add_synchronization=True,
            synchronization_or_overhead_not_part_of_wall_only_calibration=True,
            native_sampler_HEAD_and_witness_arithmetic_unchanged=True,
            original_terminal_result_returned=True))
        if path.stat().st_size>128*2**20:raise ValueError('Retain first trace quota failure')
        return result
    resident.after_request_finished=finished
