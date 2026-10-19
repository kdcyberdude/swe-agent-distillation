"""Closed original-native quality endpoint; no candidate or convergence claim."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_fresh_native_quality_run as runner
    from . import large_sft_quality_pair as quality
    from . import large_sft_readout as energy
except ImportError:
    import large_sft_fresh_native_quality_run as runner
    import large_sft_quality_pair as quality
    import large_sft_readout as energy

base=runner.base


def payload(output,state,updates):
    import torch
    from safetensors import safe_open
    try:from . import large_sft_replicated_state_export as shared
    except ImportError:import large_sft_replicated_state_export as shared
    names=state['parameter_names'];parameters=[];moments={};digest=hashlib.sha256()
    expected={f'parameter_{index}' for index in range(len(names))}|{
        f'optimizer_{index}_{key}' for index in range(len(names)) for key in ('step','exp_avg','exp_avg_sq')}
    path=Path(output)/'rank0.training-state.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as reader:
        assert set(reader.keys())==set(state['tensors'])==expected
        for index,name in enumerate(names):
            value=reader.get_tensor(f'parameter_{index}');assert value.dtype==torch.bfloat16 and value.ndim==2 and 32 in value.shape
            parameter=torch.nn.Parameter(value,requires_grad=True);parameters.append(parameter)
            moments[parameter]={key:reader.get_tensor(f'optimizer_{index}_{key}') for key in ('step','exp_avg','exp_avg_sq')}
            assert moments[parameter]['step'].numel()==1 and float(moments[parameter]['step'])==updates
            for key,item in [(f'parameter_{index}',value)]+[(f'optimizer_{index}_{key}',item) for key,item in moments[parameter].items()]:
                record=state['tensors'][key]
                assert not record['distributed'] and record['global_shape']==record['local_shape']==list(item.shape)
                assert record['dtype']==str(item.dtype) and record['parameter_name']==name
                if key.startswith('optimizer_'):assert record['optimizer_key']==key.split('_',2)[2]
            assert all(item.shape==value.shape and item.dtype==value.dtype for key,item in moments[parameter].items() if key!='step')
            digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
        actual=shared.digest(parameters,names,SimpleNamespace(state=moments))
    assert state['shared_export']['replica_tensor_sha256']==[actual]*6
    return dict(tensors=len(expected),adapter_sha256=digest.hexdigest(),replica_tensor_sha256=actual,
        payload_sha256=base.sha(path),all_adapter_and_Adam_payload_values_finite=True,exact_Adam_step=updates)


def closed(directory):
    directory=Path(directory);evidence={}
    def read(path,cap=32*2**20):
        path=Path(path);assert path.is_file() and path.stat().st_size<=cap
        evidence[str(path)]=base.sha(path);return base.read(path)
    job,launch,receipt=[read(directory/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    assert launch['job_sha256']==base.sha(directory/'job.json') and launch['source_sha256']==job['source_sha256']
    pins=job['source_sha256']
    for name,digest in pins.items():assert base.sha(directory/'sources'/digest)==digest,name
    path=job['command'][job['command'].index('--plan')+1];plan=read(directory/'sources'/pins[path]);output=directory/'worker'
    assert Path(job['command'][1]).name=='large_sft_fresh_native_quality_run.py'
    for module in (runner,runner.worker,runner.worker.seed):assert str(Path(module.__file__).absolute()) in pins
    assert plan['plan_path']==path and plan['job_label']==job['label'] and Path(plan['queue_directory']).resolve()==directory.resolve()
    assert Path(plan['artifact_directory']).resolve()==output.resolve() and plan['GPU_UUIDs']==launch['uuids']
    assert all(pins.get(name)==digest for name,digest in plan['source_sha256'].items())
    assert plan['mode']=='pilot' and plan['attention']=='native' and plan['updates']==2 and plan['minimum_seconds']==0
    assert type(plan['seed']) is int and plan['seed'] in (7,11) and plan['native_default_allocator']
    assert not launch['environment'].get('PYTORCH_ALLOC_CONF') and not launch['environment'].get('PYTORCH_CUDA_ALLOC_CONF')
    inner=read(output/'launch.json');summary=read(output/'summary.json')
    assert inner['plan_sha256']==pins[path]==summary['plan_sha256']
    assert summary['passed'] and summary['updates']==2 and not summary['energy_capture_error']
    assert summary['mode']=='pilot' and summary['attention']=='native' and summary['peak_trainer_rss_bytes']<=192*2**30
    assert all(code==0 for code in summary['exit_codes']) and summary['collector_exit_codes']=={}
    fixture=read(directory/'sources'/plan['quality_fixture']['sha256']);training=read(directory/'sources'/pins[plan['inputs']])
    scored=read(output/'quality.json')
    assert scored['attention']=='gemma_tiled_efficient_training_v8'
    assert scored['inputs_sha256']==plan['quality_fixture']['sha256'] and scored['training_inputs_sha256']==pins[plan['inputs']]
    score=quality.aggregate_quality(scored,fixture,training)
    audit=read(directory/'sources'/plan['matched_initial_adapter_CPU_audit']['sha256'])
    expected=audit[f"seed{plan['seed']}_CPU_initial_adapter_sha256"]
    original_metadata=read(directory/'sources'/audit['metadata']['sha256'])
    results=[];states=[]
    for rank in range(6):
        result=read(output/f'rank{rank}.result.json');rows=read(output/f'rank{rank}.json')
        assert result['rank']==rows['rank']==rank and result['rows']==rows['rows'] and len(result['rows'])==3
        assert result['cleanup_complete'] and result['optimizer_steps']==2 and result['all220_LoRA_gradients']
        assert result['raw_gathers']==360 and result['complete_group_autograd'] and not result['hidden_input_gradient']
        assert result['original_adapter_sha256']==expected and result['postupdate_adapter_sha256']!=expected
        proof=result['initialization']
        assert proof['seed']==plan['seed'] and proof['initial_adapter_sha256']==expected and proof['CPU_audit']==plan['matched_initial_adapter_CPU_audit']
        assert proof['all220_initial_adapter_bytes_match'] and proof['all60_checkpoint_scalars_match']
        assert proof['checkpoint_layer_scalar_sha256']==plan['expected_checkpoint_layer_scalar_sha256']
        for index,row in enumerate(result['rows']):
            assert row['repetition']==index and row['warmup']==(index==0) and row['optimizer_step']==max(1,index)
            assert row['input_tokens']==plan['operation']['actual_tokens'][rank]
            assert row['target_tokens']==len(training['examples'][rank]['input_ids'])-training['examples'][rank]['loss_start']
            assert row['raw_gathers']==120 and row['completion']['stable_trainable_tensors']==220 and row['completion']['full60']
            sync=row['gradient_sync'];assert sync['parameters']==220 and sync['world_size']==sync['gradient_divisor']==sync['loss_world_size_scale']==6
            assert math.isfinite(row['global_loss_contribution']) and row['global_loss_contribution']>=0
            assert math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm']>0
            assert index<2 or row['nonzero_lora_a_gradient_count']>0
        state=read(output/f'rank{rank}.training-state.json');states.append(state);results.append(result)
        assert state['rank']==rank and state['world_size']==6 and state['format']=='sft_local_adapter_adam_state_v1'
        assert state['parameter_names']==original_metadata['parameter_names'] and len(state['parameter_names'])==220
        assert state['full_adapter_file'] is None and state['shared_export']['physical_state_files']==1
        assert state['shared_export']['all_adapter_and_tensor_Adam_bytes_equal']
        for index,name in enumerate(state['parameter_names']):
            assert 'lora_' in name and state['tensors'][f'parameter_{index}']['global_shape']==original_metadata['tensors'][f'parameter_{index}']['global_shape']
    assert len({result['postupdate_adapter_sha256'] for result in results})==1
    assert all(states[0]['tensors']==state['tensors'] and states[0]['shared_export']==state['shared_export'] for state in states)
    assert len({(p.stat().st_dev,p.stat().st_ino) for p in [output/f'rank{rank}.training-state.safetensors' for rank in range(6)]})==1
    actual=payload(output,states[0],2);assert actual['tensors']==880 and actual['adapter_sha256']==results[0]['postupdate_adapter_sha256']
    for rep in range(3):assert len({result['rows'][rep]['adapter_grad_norm'] for result in results})==1
    trace=output/'energy.jsonl';assert trace.stat().st_size<=64*2**20;evidence[str(trace)]=base.sha(trace)
    with trace.open() as file:samples=energy.energy_samples((json.loads(line) for line in file if line.strip()),plan['GPU_UUIDs'])
    assert type(inner.get('job_start_ns')) is int and inner['job_start_ns']>0
    endpoints=energy.endpoint_intervals([result['rows'] for result in results],inner,samples)
    assert all(value['energy']['boundary_brackets_complete'] for value in endpoints.values())
    return dict(schema='large_sft_fresh_native_quality_control_v1',passed=True,job=str(directory),seed=plan['seed'],updates=2,
        score=score,quality_policy=quality.POLICY,initial_adapter_sha256=expected,final_adapter_sha256=actual['adapter_sha256'],payload=actual,
        endpoints=endpoints,whole_queue_job_seconds=receipt['wall_seconds'],peak_host_GiB=summary['peak_trainer_rss_bytes']/2**30,
        initialization_and_all60_checkpoint_scalars_verified=True,closed_original_native_control_complete=True,
        training_trajectory_diagnostics=[dict(update=rep,norm=results[0]['rows'][rep]['adapter_grad_norm'],
            global_loss=math.fsum(result['rows'][rep]['global_loss_contribution'] for result in results)) for rep in (1,2)],
        source_archive_join=True,reader_sha256=base.sha(__file__),evidence_sha256=evidence,
        training_quality_qualified=False,MFU_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
