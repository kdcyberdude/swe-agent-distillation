"""Original deep pilot checks plus closure of every asynchronous diagnostic."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_async_diagnostic_model as model
    from . import large_sft_fresh_GPU24_VJP_readout as parent
except ImportError:
    import large_sft_fresh_async_diagnostic_model as model
    import large_sft_fresh_GPU24_VJP_readout as parent

base=model.base
pilot=SimpleNamespace(**{**vars(model.pilot),'validate_plan':parent.closed_validate})
closed_validate=FunctionType(model.validate_plan.__code__,{**model.validate_plan.__globals__,'pilot':pilot},'validate_plan')
reader_model=SimpleNamespace(**{**vars(parent.reader_model),'validate_plan':closed_validate})
validate_results=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'model':reader_model},'validate_results')
read_model=FunctionType(parent.read_model.__code__,{**parent.read_model.__globals__,'validate_results':validate_results},'closed')


def closed(directory):
    directory=Path(directory);report=read_model(directory);records=[]
    for rank in range(6):
        result=base.read(directory/'worker'/f'rank{rank}.result.json');proof=result['async_diagnostics']
        assert proof['rank']==rank and proof['updates_including_reset_warmup']==len(proof['records'])==3 and proof['slots']==2
        assert proof['all_hash_change_checks_and_gradient_files_complete'] and proof['all_buffers_returned'] and proof['worker_thread_closed']
        assert proof['parameter_copies_ordered_on_original_stream'] and proof['host_reads_only_after_copy_event']
        assert len(result['optimizer_finite_checks'])==len(result['optimizer_update_evidence'])==len(result['owned_document_gradients'])==3
        for repetition,record in enumerate(proof['records']):
            finite=result['optimizer_finite_checks'][repetition];assert finite['repetition']==repetition and finite['expected_Adam_step']==max(1,repetition)
            assert finite['parameters']==220 and finite['finite_adapters_and_Adam_moments']
            assert result['optimizer_update_evidence'][repetition]=={**record['adapter_byte_evidence'],'finite_adapters_and_Adam_moments':True}
            assert result['owned_document_gradients'][repetition]==record['owned_document_gradients']
            assert record['host_access_after_successful_event_query'] and record['background_owning_device_verified']
            assert record['event_recorded_monotonic_seconds']<=record['event_query_succeeded_monotonic_seconds']<=record['hash_finished_monotonic_seconds']<=record['persistence_finished_monotonic_seconds']
            assert int(record['persistence_finished_monotonic_seconds']*1e9)<=result['async_diagnostics_closure_monotonic_ns']
        assert 'runtime_digest_profiles' not in result and 'runtime_optimizer_validation_profiles' not in result
        records.append(dict(rank=rank,requested_pinned_bytes=proof['requested_pinned_bytes'],all3_before_after_SHA_and_owned_files_closed=True))
    return {**report,'schema':'large_sft_fresh_async_diagnostic_pilot_v1','async_diagnostics':records,
        'all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained':True,
        'training_arithmetic_unchanged_from_two_card_control':True,'MFU_qualified':False,'training_quality_qualified':False,'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
