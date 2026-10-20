"""Original common600 work/counter/energy audit plus expanded-storage lifetimes."""
import argparse,json
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_async_sustained_readout as parent
    from . import large_sft_fresh_decode_expand_sustained_run as runner
    from . import large_sft_fresh_decode_expand_readout as pilot_reader
except ImportError:
    import large_sft_fresh_async_sustained_readout as parent
    import large_sft_fresh_decode_expand_sustained_run as runner
    import large_sft_fresh_decode_expand_readout as pilot_reader

base=runner.base;model=runner.worker.pilot
closed_validate=FunctionType(runner.validate_plan.__code__,{**runner.validate_plan.__globals__,
    'validate_pilot':pilot_reader.closed_validate},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')
read_async=FunctionType(parent.read_async.__code__,{**parent.read_async.__globals__,'read_model':read_model},'closed')
read_common600=FunctionType(parent.closed.__code__,{**parent.closed.__globals__,'runner':runner,'read_async':read_async},'closed')


def closed(directory):
    directory=Path(directory);report=read_common600(directory);updates=report['updates']
    results=[base.read(directory/'worker'/f'rank{rank}.result.json') for rank in range(6)]
    assert ['frozen_input_embedding_rows' in result for result in results]==[False,False,True,False,False,False]
    row=results[2]['frozen_input_embedding_rows']
    assert row['selected_scaled_embedding_words_exact']==24358656 and row['original_parameter_object_released']
    assert row['measured_requested_byte_decrease_after_CUDA_join']==row['freed_logical_bytes']==2767757824
    assert row['full_head_retained_on_last_stage_required'] and not row['training_objective_or_arithmetic_changed']
    assert results[5]['full_tied_LM_head_shape']==[262144,5376]
    retained={};lookahead={}
    for rank,result in enumerate(results):
        proof=result['GPU2_host_field_lookahead'];assert proof['rank']==rank and proof['enabled'] and proof['restored'] and not proof['failed']
        layers=next(last-first for card,first,last in runner.worker.foundation.parent.worker.__globals__['schedule'].STAGES if card==rank)
        assert sum(context['calls'] for context in proof['contexts'])==layers*32*6*(updates+1)
        assert sum(context['prefetched_logical_bytes'] for context in proof['contexts'])>0
        lookahead[str(rank)]=proof
        cache=result['prepared_weights_after_close']
        if rank in model.SELECTED_BY_RANK:
            proof=cache['decoded_weight_residency'];assert proof['selected_stems']==sorted(model.SELECTED_BY_RANK[rank])
            assert proof['cap_bytes']==proof['peak_bytes']==proof['released_after_join_bytes']==model.RESIDENT_BY_RANK[rank]
            assert proof['live_bytes']==0 and proof['misses']==len(model.SELECTED_BY_RANK[rank]) and proof['hits']>1000
            retained[str(rank)]=proof
        else:assert 'decoded_weight_residency' not in cache
    return {**report,'schema':'large_sft_fresh_decode_expand_sustained_readout_v1',
        'expanded_storage_actual_model_lifetimes_closed':True,'frozen_input_embedding_rows':row,
        'decoded_weight_residency_by_rank':retained,'host_field_lookahead_by_rank':lookahead,
        'MFU_qualified':False,'training_quality_qualified':False,
        'scope':'Original continuous600, all-minute native work/DRAM/PCIe/energy and every diagnostic; matched longer quality across seeds and whole-job comparison remain separate.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
