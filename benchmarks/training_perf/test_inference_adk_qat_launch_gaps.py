from inference_adk_qat_launch_gaps import analyze


def event(category,start,duration,correlation,name='op'):
    return dict(cat=category,ts=start,dur=duration,ph='X',name=name,args=dict(correlation=correlation))


def test_late_submission_is_only_gap_before_matching_API_starts():
    value=analyze([event('cuda_runtime',0,1,1),event('kernel',2,3,1),
        event('cuda_runtime',10,1,2),event('kernel',12,3,2)])
    assert value['span_us']==13 and value['activity_union_us']==6 and value['gap_us']==7
    assert value['submission_late_us']==5 and value['runtime_matched_count']==2


def test_graph_internal_gaps_are_not_attributed_to_late_host_submission():
    value=analyze([event('cuda_runtime',0,1,1,'cudaGraphLaunch'),
        event('kernel',2,3,1),event('kernel',7,2,1),event('kernel',12,2,1)])
    assert value['gap_us']==5 and value['submission_late_us']==0


def test_overlap_copies_and_unknown_or_invalid_correlations_remain_conservative():
    events=[event('kernel',2,3,1),event('gpu_memcpy',4,4,5),event('kernel',12,3,2),
        event('cuda_runtime',10,1,2),event('cuda_runtime',100,1,3),event('kernel',18,1,3)]
    value=analyze(events)
    assert value['activity_union_us']==10 and value['gap_us']==7
    assert value['submission_late_us']==2 and value['invalid_launch_clock_pairs']==1


def test_scope_overlap_uses_only_the_matching_launch_thread_and_late_interval():
    events=[event('kernel',2,3,1),event('kernel',12,3,2),event('cuda_runtime',10,1,2)]
    events[-1]['tid']=7
    events += [dict(event('cpu_op',4,5,3,'prepare_inputs'),tid=7),
        dict(event('cpu_op',5,6,4,'other_thread'),tid=8),
        dict(event('cpu_op',11,1,5,'after_submission'),tid=7)]
    scopes=analyze(events)['largest_gaps'][0]['overlapping_launch_thread_scopes']
    assert scopes==[dict(name='prepare_inputs',category='cpu_op',overlap_us=4,event_duration_us=5)]
