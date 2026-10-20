"""Original deep storage/math/diagnostic checks over every common600 update."""
import argparse
import inspect
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_async_sustained_run as runner
    from . import large_sft_fresh_async_completion_readout as parent
    from . import large_sft_fresh_native_quality_readout as native_payload
except ImportError:
    import large_sft_fresh_async_sustained_run as runner
    import large_sft_fresh_async_completion_readout as parent
    import large_sft_fresh_native_quality_readout as native_payload

base=runner.base
short=parent.parent.parent


def replace(original,seams):
    changed=original
    for before,after,count in seams:
        assert changed.count(before)==count,(before,changed.count(before),count)
        changed=changed.replace(before,after,count)
    inverse=changed
    for before,after,count in reversed(seams):inverse=inverse.replace(after,before,count)
    assert inverse==original
    return changed


CORE_SEAMS=[
    ('    assert len(results)==6','    updates=results[0][\'optimizer_steps\']\n    assert len(results)==6',1),
    ("result['optimizer_steps']==2","result['optimizer_steps']==updates",1),
    ("len(result['rows'])==3","len(result['rows'])==updates+1",1),
    ("result['rows'][2]['stop_monotonic_seconds']","result['rows'][-1]['stop_monotonic_seconds']",1),
    ('for repetition in range(3):','for repetition in range(updates+1):',1),
    ('for i in (1,2)]','for i in range(1,updates+1)]',1),
    ('updates=2,','updates=updates,',1),
    ('100*2*FLOPS','100*updates*FLOPS',2),
    ('sum(steps)/2','sum(steps)/updates',1),
]
DEEP_SEAMS=[
    ('    model.validate_plan(plan);','    updates=results[0][\'optimizer_steps\']\n    model.validate_plan(plan);',1),
    ("len(result['overlap_lifetimes'])==3","len(result['overlap_lifetimes'])==updates+1",1),
    ("len(result['gradient_trajectory_diagnostics'])==3","len(result['gradient_trajectory_diagnostics'])==updates+1",1),
    ("{2:10944,4:9216}.get(rank,0)","{2:3648,4:3072}.get(rank,0)*(updates+1)",1),
    ('for rep in range(3):','for rep in range(updates+1):',1),
    ("'all_three_actual_updates_finite_and_identical_across_ranks'","'all_actual_updates_finite_and_identical_across_ranks'",1),
    ("'full_model_memory_admitted_for_this_short_run'","'full_model_memory_admitted_for_this_run'",1),
]
ASYNC_SEAMS=[
    ('directory=Path(directory);report=read_model(directory);records=[]',
     "directory=Path(directory);report=read_model(directory);records=[];updates=report['updates']",1),
    ('==3','==updates+1',2),
    ('all3_before_after_SHA_and_owned_files_closed','all_update_before_after_SHA_and_owned_files_closed',1),
]


def audit_source():return replace(short.validate_results.__globals__['audit_source'](),CORE_SEAMS)
def source():return replace(short.source(),DEEP_SEAMS)
def async_source():return replace(inspect.getsource(parent.parent.closed),ASYNC_SEAMS)


trajectory=short.validate_results.__globals__['check_trajectory']
trajectory_source=replace(inspect.getsource(trajectory),[
    ("plan['first_gradient_reference'] if repetition<2 else None","_reference(plan,repetition)",1)])
namespace={**trajectory.__globals__,'_reference':runner.worker.stopping.reference}
exec(compile(trajectory_source,__file__+':same_diagnostic_norm_checks_seed_aware','exec'),namespace)
check_trajectory=namespace['check_trajectory']
closed_validate=FunctionType(runner.validate_plan.__code__,{**runner.validate_plan.__globals__,'validate_pilot':parent.closed_validate},'validate_plan')
reader_model=SimpleNamespace(**{**vars(short.reader_model),'validate_plan':closed_validate})
namespace={**short.validate_results.__globals__,'model':reader_model,'audit_source':audit_source,'check_trajectory':check_trajectory}
exec(compile(source(),__file__+':same_every_update_storage_and_finite_checks','exec'),namespace)
validate_results=namespace['validate_results']
read_model=FunctionType(short.read_model.__code__,{**short.read_model.__globals__,'validate_results':validate_results},'closed')
namespace={**parent.parent.closed.__globals__,'read_model':read_model}
exec(compile(async_source(),__file__+':same_all_update_hashes_files_and_event_closure','exec'),namespace)
read_async=namespace['closed']


def closed(directory):
    directory=Path(directory);report=read_async(directory)
    job=base.read(directory/'job.json');pins=job['source_sha256'];path=job['command'][job['command'].index('--plan')+1]
    plan=base.read(directory/'sources'/pins[path]);output=directory/'worker'
    assert job['gpus']==list(range(6)) and job['max_ram_gib']==176 and job['timeout_seconds']==1310
    results=[base.read(output/f'rank{rank}.result.json') for rank in range(6)]
    updates,start_ns=runner.measurement.common_start(results);assert updates==report['updates']
    audit=runner.reference(plan['matched_initial_adapter_CPU_audit']);metadata=runner.reference(audit['metadata'])
    expected=audit[f"seed{plan['seed']}_CPU_initial_adapter_sha256"]
    for result in results:
        assert result['initial_adapter_sha256']==expected
        assert result['matched_initial_adapter']==dict(seed=plan['seed'],audit=plan['matched_initial_adapter_CPU_audit'],
            all220_initial_adapter_bytes_match=True,initial_adapter_sha256=expected)
    state=base.read(output/'rank0.training-state.json');assert state['parameter_names']==metadata['parameter_names']
    payload=native_payload.payload(output,state,updates);assert payload['tensors']==880
    fixture=base.read(plan['inputs']);launch=base.read(output/'launch.json')
    energy_path=output/'energy.jsonl';assert energy_path.stat().st_size<=64*2**20
    with energy_path.open() as file:
        measurement=runner.measurement.measure(plan,results,fixture['examples'],launch,output,[json.loads(line) for line in file if line.strip()])
    summary=base.read(output/'summary.json');assert summary['collector_exit_codes']==dict.fromkeys(map(str,range(6)),0)
    assert measurement['common600']['start_ns']==start_ns
    return {**report,'schema':'large_sft_fresh_async_sustained_readout_v1','seed':plan['seed'],'payload':payload,
        'measurement':measurement,'actual_GPU_execution_source_and_all_update_diagnostics_verified':True,
        'all6_same600_DRAM_PCIe_energy_and_ten_windows_verified':True,
        'sustained600s_qualified':False,'MFU_qualified':False,'training_quality_qualified':False,
        'scope':'Actual sustained measurement; matched longer native quality and whole-job comparison remain required.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
