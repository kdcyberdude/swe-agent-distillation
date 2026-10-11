"""Original all6 native controller and shared conservative minute reader."""
from pathlib import Path
from types import FunctionType
held=__import__('baseline32k-large-SFT600-observer-full600-controller-v1')
worker=__import__('baseline32k-large-SFT600-observer-query600-worker-v1')
WORKER=worker.ENTRY
inherited_outputs=FunctionType(held.validate_observer_outputs.__code__,
    dict(held.validate_observer_outputs.__globals__,worker=worker),'validate_observer_outputs')


def validate_observer_outputs(output,results,plan):
    result=inherited_outputs(output,results,plan)
    for rank in range(6):
        value=worker.read(output/f'rank{rank}.SFT600-observer.json')
        worker.require(value['query_policy']==worker.binding.POLICY and value['actual_event_completion_bounds'] is True
            and (not value['capture_complete'] or value['query_thread_stopped']), 'Actual completion method and thread closure')
        handles=[]
        for row in value['records']:
            if not row['completed']:continue
            worker.require(row['status']=='complete_actual_query_envelopes' and row['time_bounds_verified']
                and row['stream_join_verified'] and 0<row['start_ns_min']<=row['start_ns_max']
                and 0<row['end_ns_min']<=row['end_ns_max'] and row['start_ns_min']<=row['end_ns_max']
                and len(row['event_handles'])==2 and all(type(h) is int and h>0 for h in row['event_handles']),
                'Actual bounded first/last event envelopes; no duration interpolation')
            handles.extend(row['event_handles'])
        worker.require(len(handles)==len(set(handles)), 'No completed event handle recycling within rank')
    result.update(actual_event_completion_method=worker.binding.POLICY,under_training_clock_qualified=False,
        observation_scope='Conservative whole-unit useful FLOP bounds; straddles retain lower/upper, no interpolation.')
    return result


main=FunctionType(held.main.__code__,dict(held.main.__globals__,WORKER=WORKER,
    validate_observer_outputs=validate_observer_outputs),'main',held.main.__defaults__)
main.sft600_source_inverse_verified=held.main.sft600_source_inverse_verified
if __name__=='__main__':main()
