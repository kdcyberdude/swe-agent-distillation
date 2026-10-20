"""Original full600 numerical/storage/counter/energy audit for33 lossless caches."""
import argparse,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_async_sustained_readout as parent
    from . import large_sft_fresh_cache33_sustained_run as runner
    from . import large_sft_fresh_cache33_readout as pilot_reader
except ImportError:
    import large_sft_fresh_async_sustained_readout as parent
    import large_sft_fresh_cache33_sustained_run as runner
    import large_sft_fresh_cache33_readout as pilot_reader
base=runner.base;model=runner.worker.pilot
closed_core=FunctionType(runner.validate_core.__code__,{**runner.validate_core.__globals__,'validate_pilot':pilot_reader.closed_validate},'validate_plan')
closed_validate=FunctionType(runner.validate_plan.__code__,{**runner.validate_plan.__globals__,'validate_core':closed_core},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate,'GPU_MLP':model.GPU_MLP})
original_legacy=parent.validate_results.__globals__['legacy']
legacy=SimpleNamespace(**{**vars(original_legacy),'GPU_MLP':model.GPU_MLP,'schedule':model.schedule})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model,'legacy':legacy},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_common600=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'runner':runner,'read_async':read_async},'closed')


def closed(directory):
    directory=Path(directory);report=read_common600(directory);updates=report['updates'];job=base.read(directory/'job.json')
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/job['source_sha256'][path])
    launch=base.read(directory/'worker/launch.json');proof=runner.reference(plan['collector_CPU_isolation'])
    assert launch['trainer_CPUs']==proof['trainer_CPUs'] and launch['collector_CPUs']==proof['collector_CPUs']
    assert launch['CPU_isolation_proof']==plan['collector_CPU_isolation']
    results=[base.read(directory/'worker'/f'rank{rank}.result.json') for rank in range(6)]
    assert ['frozen_input_embedding_rows' in result for result in results]==[False,False,True,False,False,False]
    row=results[2]['frozen_input_embedding_rows']
    assert row['selected_scaled_embedding_words_exact']==24358656 and row['original_parameter_object_released']
    assert row['measured_requested_byte_decrease_after_CUDA_join']==row['freed_logical_bytes']==2767757824
    assert row['full_head_retained_on_last_stage_required'] and not row['training_objective_or_arithmetic_changed']
    assert results[5]['full_tied_LM_head_shape']==[262144,5376]
    checked=0
    for rank,result in enumerate(results):
        look=result['GPU2_host_field_lookahead'];assert look['rank']==rank and look['enabled']==(rank==2) and look['restored'] and not look['failed']
        if rank==2:
            assert sum(context['calls'] for context in look['contexts'])==9*32*6*(updates+1)
            assert sum(context['prefetched_logical_bytes'] for context in look['contexts'])>0
        else:assert not look['contexts']
        cache=result['prepared_weights_after_close']
        if rank==2:
            retained=cache['decoded_weight_residency'];assert retained['selected_stems']==sorted(model.SELECTED)
            assert retained['cap_bytes']==retained['peak_bytes']==retained['released_after_join_bytes']==model.RESIDENT_BYTES
            assert retained['live_bytes']==0 and retained['misses']==10 and retained['hits']>1000
        else:assert 'decoded_weight_residency' not in cache
        for epoch in result['rows']:
            for document in epoch['documents']:
                for layer in document['execution']['layers']:
                    index=layer['index'];cache=layer['value_cache'];assert cache['lossless_GPU_MLP']==(index in model.GPU_MLP)
                    if index not in model.ADDED.values():continue
                    assert model.ADDED[rank]==index and cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==32
                    assert not cache['floating_point_cache_arithmetic_changed']
                    assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
                    checked+=1
    assert checked==12*(updates+1)
    return {**report,'schema':'large_sft_fresh_cache33_sustained_readout_v1','total_cache_sites':33,
        'additional_cache_scopes_checked':checked,'collector_CPU_isolation':proof,'all_current_storage_lifetimes_closed':True,
        'MFU_qualified':False,'training_quality_qualified':False,
        'scope':'Original continuous600/all-ten-window work, same-windowDRAM/PCIe/energy and all diagnostics. Longer native quality across seeds and whole-job equivalent-quality comparison remain required.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
