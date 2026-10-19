"""Close native evaluation of a retained pilot endpoint and pair its NLL.

This two-update screen does not establish sustained MFU or longer/multiple-seed
training quality. Gradient trajectory differences remain diagnostics.
"""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_retained_quality as runner
    from . import large_sft_fresh_native_quality_readout as native_reader
    from . import large_sft_fresh_GPU24_VJP_readout as pilot_reader
except ImportError:
    import large_sft_retained_quality as runner
    import large_sft_fresh_native_quality_readout as native_reader
    import large_sft_fresh_GPU24_VJP_readout as pilot_reader

base=runner.base
quality=native_reader.quality


def compare(native,candidate):
    plan=candidate['plan'];control=candidate['native_plan'];pilot=candidate['pilot_plan']
    assert native['passed'] and native['closed_original_native_control_complete']
    assert native['seed']==plan['evaluation_seed']==control['seed']==7
    assert native['updates']==plan['retained_state']['completed_measured_updates']==pilot['updates']==2
    assert plan['quality_fixture']==control['quality_fixture']
    for key in ('checkpoint_identity','operation','GPU_UUIDs','expected_checkpoint_layer_scalar_sha256'):
        assert plan[key]==control[key]==pilot[key],key
    assert plan['source_sha256'][plan['inputs']]==control['source_sha256'][control['inputs']]==pilot['source_sha256'][pilot['inputs']]
    assert native['initial_adapter_sha256']==candidate['pilot_initial_adapter_sha256']
    scorer=str(base.HERE/'large_sft_quality.py')
    assert plan['source_sha256'][scorer]==control['source_sha256'][scorer]
    result=quality.paired_bootstrap(native['score']['per_repo'],candidate['score']['per_repo'])
    return dict(native_nll=native['score']['nll'],candidate_nll=candidate['score']['nll'],
        paired_heldout=result,matched_seed_and_two_update_identity_verified=True,
        short_heldout_endpoint_passed=result['passed'],training_quality_qualified=False,
        MFU_qualified=False,gradient_trajectory_is_diagnostic_only=True)


def closed(directory,native_directory):
    directory=Path(directory);evidence={}
    def read(path):
        path=Path(path);assert path.is_file() and path.stat().st_size<=32*2**20
        evidence[str(path)]=base.sha(path);return base.read(path)
    job,launch,receipt=[read(directory/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    pins=job['source_sha256']
    assert launch['job_sha256']==base.sha(directory/'job.json') and launch['source_sha256']==pins
    for name,digest in pins.items():assert base.sha(directory/'sources'/digest)==digest,name
    path=job['command'][job['command'].index('--plan')+1];plan=read(directory/'sources'/pins[path])
    assert Path(job['command'][1]).name==Path(runner.__file__).name
    assert pins[str(Path(runner.__file__).absolute())]==base.sha(runner.__file__)
    assert plan['plan_path']==path and plan['job_label']==job['label']
    assert Path(plan['queue_directory']).resolve()==directory.resolve() and plan['GPU_UUIDs']==launch['uuids']
    assert all(pins.get(name)==digest for name,digest in plan['source_sha256'].items())
    assert plan['mode']=='evaluation_only' and plan['attention']=='common_native' and plan['updates']==plan['minimum_seconds']==0
    assert not launch['environment'].get('PYTORCH_ALLOC_CONF') and not launch['environment'].get('PYTORCH_CUDA_ALLOC_CONF')
    output=directory/'worker';assert Path(plan['artifact_directory']).resolve()==output.resolve()
    inner=read(output/'launch.json');summary=read(output/'summary.json')
    assert inner['plan_sha256']==summary['plan_sha256']==pins[path]
    assert summary['passed'] and summary['evaluation_complete'] and summary['updates']==0
    assert summary['mode']=='evaluation_only' and summary['attention']=='common_native'
    assert not summary['energy_capture_error'] and all(code==0 for code in summary['exit_codes']) and summary['collector_exit_codes']=={}
    assert summary['peak_trainer_rss_bytes']<=plan['cost']['host_max_ram_gib']*2**30
    scored=read(output/'quality.json')
    assert scored['attention']=='gemma_tiled_efficient_training_v8'
    assert scored['inputs_sha256']==plan['quality_fixture']['sha256'] and scored['training_inputs_sha256']==pins[plan['inputs']]
    score=quality.aggregate_quality(scored,read(directory/'sources'/plan['quality_fixture']['sha256']),read(directory/'sources'/pins[plan['inputs']]))
    record=plan['retained_state']
    for key in ('metadata','payload'):assert pins[record[key]['path']]==record[key]['sha256']
    state=read(directory/'sources'/record['metadata']['sha256'])
    endpoint=native_reader.payload(Path(record['metadata']['path']).parent,state,2)
    assert endpoint['payload_sha256']==record['payload']['sha256'] and endpoint['adapter_sha256']==record['adapter_sha256']
    for rank in range(6):
        result=read(output/f'rank{rank}.result.json')
        assert result['rank']==rank and result['cleanup_complete'] and result['evaluation_complete']
        assert result['optimizer_steps']==result['measured_updates']==0 and result['source_completed_updates']==2
        assert result['restored_adapter_sha256']==result['final_adapter_sha256']==record['adapter_sha256']
        assert result['checkpoint_layer_scalar_sha256']==plan['expected_checkpoint_layer_scalar_sha256']
        assert not result['source_Adam_restored'] and not result['all220_LoRA_gradients'] and not result['complete_group_autograd']
        assert result['allocator']=='default'
    pilot_directory=Path(plan['candidate_job']);pilot=pilot_reader.closed(pilot_directory)
    assert pilot['passed'] and pilot['updates']==2
    assert Path(record['metadata']['path']).resolve()==(pilot_directory/'worker/rank0.training-state.json').resolve()
    assert Path(record['payload']['path']).resolve()==(pilot_directory/'worker/rank0.training-state.safetensors').resolve()
    pilot_job=read(pilot_directory/'job.json');pilot_path=pilot_job['command'][pilot_job['command'].index('--plan')+1]
    pilot_plan=read(pilot_directory/'sources'/pilot_job['source_sha256'][pilot_path])
    initial=read(pilot_directory/'worker/rank0.result.json')['initial_adapter_sha256']
    native=native_reader.closed(native_directory)
    native_job=read(Path(native_directory)/'job.json');native_path=native_job['command'][native_job['command'].index('--plan')+1]
    native_plan=read(Path(native_directory)/'sources'/native_job['source_sha256'][native_path])
    result=compare(native,dict(plan=plan,native_plan=native_plan,pilot_plan=pilot_plan,score=score,pilot_initial_adapter_sha256=initial))
    return dict(schema='large_sft_fresh_retained_quality_pair_v1',passed=True,**result,score=score,
        candidate_training_job=str(pilot_directory),native_training_job=str(native_directory),evaluation_job=str(directory),
        endpoint=endpoint,whole_evaluation_queue_seconds=receipt['wall_seconds'],peak_host_GiB=summary['peak_trainer_rss_bytes']/2**30,
        evidence_sha256=evidence,reader_sha256=base.sha(__file__),scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed,args.native),indent=2,allow_nan=False)+'\n')
