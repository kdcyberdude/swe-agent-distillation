import pytest

from benchmarks.training_perf import large_sft_token_pipeline_readout as candidate


def fixture():
    plan=dict(operation=dict(actual_tokens=candidate.TOKENS,global_target_tokens=2027),
        token_stages=[list(row) for row in candidate.schedule.STAGES],token_GPU_MLP=list(candidate.schedule.GPU_MLP),
        norm_native_reductions=False,reference_gradient_norms=[2.,2.,3.],diagnostic_worker_version=2,
        checkpoint_identity=dict(stat=[1,2,100,4],bytes=100,header_sha256='a'*64))
    results=[]
    for rank in range(6):
        _,first,last=next(row for row in candidate.schedule.STAGES if row[0]==rank)
        cap=(28 if rank in (0,1,5) else 23)*2**30
        result=dict(rank=rank,complete=True,cleanup_complete=True,optimizer_steps=2,
            initial_adapter_sha256='same',allocator_cap_bytes=cap,peak_GPU_allocated_bytes=cap-1024,
            peak_GPU_reserved_bytes=cap,rows=[],raw_owner_closed=True,
            checkpoint_identity_verified=dict(stat=[1,2,100,4],header_sha256='a'*64,header_bytes=16),
            prepared_weights_after_close=dict(layers=list(range(first,last)),closed=True,failed=False,
                prepared_bytes=0,entries=0,misses=first+1,hits=100))
        for repetition,(start,stop) in enumerate(((0.,60.),(100.,160.),(165.,225.))):
            documents=[]
            for document,total in enumerate(candidate.TOKENS):
                layers=[]
                for index in range(first,last):
                    cached=index in candidate.schedule.GPU_MLP;width=10752 if cached else 59136
                    cache=dict(total_tokens=total,capacity_tokens=32212,closed=True,raw_BF16=True,copy_events=64,
                        puts=32,prefetches=32,takes=32,GPU_MLP_capacity_bytes=32212*48384*2 if cached else 0,
                        host_capacity_bytes=32212*width*2,host_useful_bytes=total*width*2)
                    layer=dict(index=index,replay_calls=32,skipped_attention_replays=32,attention_calls=32,
                        native_projection_checks=dict(O=0,gate=0,up=0,down=0),
                        projection_reuses=dict(O=32,gate=32,up=32,down=32),value_cache=cache)
                    if index%6==5:
                        layer['global_statistics']=[dict(stored=0,consumed=0),
                            dict(stored=candidate.statistics.planes(total)*4,consumed=candidate.statistics.planes(total)*4,
                                warm_duplicates=0,remaining_entries=0,remaining_bytes=0)]
                    layers.append(layer)
                documents.append(dict(document=document,execution=dict(layers=layers)))
            result['rows'].append(dict(repetition=repetition,warmup=repetition==0,all6_full_documents=True,
                global_target_tokens=2027,reference_grad_norm=plan['reference_gradient_norms'][repetition],
                adapter_grad_norm=plan['reference_gradient_norms'][repetition],
                original_gradient_reduction=dict(gradient_allreduces=1,presence_allreduces=1,parameters=220,
                    world_size=6,gradient_divisor=6,loss_world_size_scale=6,globally_unused=0,per_rank_call_average=False),
                documents=documents,global_loss_contributions=[1.]*6 if rank==5 else [],
                start_monotonic_seconds=start,stop_monotonic_seconds=stop))
        results.append(result)
    return plan,results


def test_measured_loop_counts_between_update_wait_and_counts_the_global_work_once():
    plan,results=fixture();report=candidate.validate_results(plan,results)
    assert report['measured_loop_seconds']==125 and report['complete_update_seconds']==[60.,60.]
    expected=100*2*candidate.FLOPS/(125*candidate.PEAK)
    assert report['measured_loop_MFU_percent']==expected
    assert report['measured_loop_MFU_percent']<report['complete_update_MFU_percent']


@pytest.mark.parametrize('failure',['padded_tail','incomplete_cache','lost_layer','unconsumed_statistics','local_call_average','unclosed_weights','unclosed_raw_owner','changed_checkpoint_header'])
def test_readout_rejects_incomplete_work_and_changed_objective(failure):
    plan,results=fixture();layer=results[2]['rows'][1]['documents'][0]['execution']['layers'][0]
    if failure=='padded_tail':layer['value_cache']['total_tokens']=32212
    elif failure=='incomplete_cache':layer['value_cache']['closed']=False
    elif failure=='lost_layer':results[2]['rows'][1]['documents'][0]['execution']['layers'].pop()
    elif failure=='unconsumed_statistics':
        global_layer=next(x for x in results[2]['rows'][1]['documents'][0]['execution']['layers'] if x['index']%6==5)
        global_layer['global_statistics'][1]['consumed']-=1
    elif failure=='local_call_average':results[2]['rows'][1]['original_gradient_reduction']['per_rank_call_average']=True
    elif failure=='unclosed_weights':results[2]['prepared_weights_after_close']['prepared_bytes']=2
    elif failure=='unclosed_raw_owner':results[2]['raw_owner_closed']=False
    else:results[2]['checkpoint_identity_verified']['header_sha256']='b'*64
    with pytest.raises(AssertionError):candidate.validate_results(plan,results)
