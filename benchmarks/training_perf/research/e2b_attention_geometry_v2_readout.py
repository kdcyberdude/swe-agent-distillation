"""Independent CPU FP64 proof assessment for the shared-KV reduction change."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def detailed(job):
    job=Path(job).resolve();began=time.monotonic()
    manifest=json.loads((job/'job.json').read_text());launch=json.loads((job/'launch.json').read_text())
    receipt=json.loads((job/'receipt.json').read_text());record=json.loads((job/'worker/attention-geometry.json').read_text())
    assert receipt['exit_code']==0 and not receipt['timed_out'] and record['status']=='geometry_components_assessed'
    assert manifest['gpus']==launch['gpus']==receipt['gpus']==[2]
    assert manifest['source_sha256']==launch['source_sha256'] and manifest['label']==job.name
    for digest in set(manifest['source_sha256'].values()):assert sha(job/'sources'/digest)==digest
    command=receipt['command'];plan_path=Path(command[command.index('--plan')+1])
    assert sha(plan_path)==record['plan_sha256']==manifest['source_sha256'][str(plan_path)]
    plan=json.loads(plan_path.read_text());old=plan['prior'];old_job=Path(old['job'])
    assert record['prior']==old and record['arithmetic_mode']==plan['arithmetic_mode']
    for binding in (old['record'],old['reference'],old['outputs'],old['plan'],old['receipt']):
        assert sha(binding['path'])==binding['sha256']==manifest['source_sha256'][binding['path']]
    old_record=json.loads(Path(old['record']['path']).read_text());old_plan=json.loads(Path(old['plan']['path']).read_text())
    assert json.loads(Path(old['receipt']['path']).read_text())['exit_code']==0
    assert old_record['reference_sha256']==old['reference']['sha256'] and old_record['outputs_sha256']==old['outputs']['sha256']
    assert old_record['reference_frozen_before_GPU_outputs'] and old_record['precision_flags_restored']
    assert record['SM']==[8,9] and record['physical_gpu']==2
    assert record['UUID']==launch['uuids'][0]=='GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
    assert launch['environment']['CUDA_VISIBLE_DEVICES']==record['UUID']
    assert record['CPU_affinity']==launch['cores'] and len(launch['cores'])==4
    assert record['precision_flags']==old_record['precision_flags']==plan['precision_flags']==[False,True,True,True]
    assert record['precision_flags_restored'] and record['peak_reserved_bytes']<=4*2**30
    assert record['full_model_loaded'] is False and record['baseline_GPU_replayed'] is False
    assert record['synthetic_operands'] and record['performance_claim'] is False and record['optimizer_steps']==0
    assert plan['geometries']==old_plan['geometries']
    for key in ('original_strict_policy_retained','cancellation_aware_policy'):
        assert plan[key]==old_plan[key]
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==2
    import torch
    from safetensors.torch import load_file
    from e2b_attention_geometry_v1_math import operands,reference
    from e2b_attention_candidate_v1_math import assess
    from e2b_attention_candidate_v1_readout import compare_report
    torch.set_num_threads(2)
    saved=load_file(old['reference']['path'],device='cpu');prior=load_file(old['outputs']['path'],device='cpu')
    assert sha(record['outputs'])==record['outputs_sha256']
    actual=load_file(record['outputs'],device='cpu');cases={}
    for geometry in plan['geometries']:
        name=geometry['name'];q,k,v,g,mask=operands(geometry['head_dim'],geometry['window'])
        for key,value in zip(('Q16','K16','V16','gO16','mask16'),(q,k,v,g,mask)):
            assert torch.equal(saved[name+'.'+key].view(torch.uint8),value.view(torch.uint8))
        refs,magnitudes,bounds=reference(q,k,v,g,mask)
        for prefix,values in zip(('reference.','magnitude.','bound.'),(refs,magnitudes,bounds)):
            for key,value in values.items():torch.testing.assert_close(saved[name+'.'+prefix+key],value,rtol=1e-12,atol=1e-15)
        branches={}
        for branch in ('native_BF16_eager','current_FP32_attention','sharedKV_FP32_attention'):
            tensors={key:(actual[name+'.'+key] if branch=='sharedKV_FP32_attention'
                else prior[name+'.'+branch+'.'+key]) for key in ('Y','gQ','gK','gV')}
            metrics={key:assess(tensors[key],refs[key],magnitudes[key],bounds[key]) for key in tensors}
            expected=(record['cases'][name]['metrics'] if branch=='sharedKV_FP32_attention'
                else old_record['cases'][name]['variants'][branch]['metrics'])
            compare_report(expected,metrics)
            assert all(t.dtype==torch.bfloat16 and t.shape==refs[key].shape for key,t in tensors.items())
            branches[branch]={'metrics':metrics,'all_signals_strict_pass':all(m['strict_original_pass'] for m in metrics.values()),
                'all_signals_cancellation_aware_pass':all(m['cancellation_aware_pass'] for m in metrics.values())}
        differences={key:int((actual[name+'.'+key].view(torch.uint8)!=prior[name+'.current_FP32_attention.'+key].view(torch.uint8)).sum())
            for key in ('Y','gQ','gK','gV')}
        assert differences==record['cases'][name]['unequal_bytes_vs_retained_current_FP32']
        cases[name]={'geometry':geometry,'branches':branches,'unequal_bytes_vs_retained_current_FP32':differences}
    supported=all(c['branches']['sharedKV_FP32_attention']['all_signals_cancellation_aware_pass'] for c in cases.values())
    assert supported==record['component_supported']
    evidence_paths=[job/'job.json',job/'launch.json',job/'receipt.json',job/'worker/attention-geometry.json',
        Path(record['outputs']),plan_path,*[Path(old[n]['path']) for n in ('record','reference','outputs','plan','receipt')]]
    return {'schema':'e2b_attention_geometry_independent_readout_v2',
        'status':'component_accuracy_supported' if supported else 'component_accuracy_held',
        'arithmetic_mode':plan['arithmetic_mode'],'component_supported':supported,'cases':cases,
        'source_sha256':manifest['source_sha256'],'evidence_sha256':{str(path):sha(path) for path in evidence_paths},
        'reader_source_sha256':sha(__file__),'serialized_operands_and_FP64_reference_recomputed':True,
        'original_strict_failures_preserved':True,'predeclared_policy_unchanged':True,
        'cancellation_bound_proved_for_CUDA_library':False,'precision_flags_restored':True,
        'synthetic_not_captured':True,'scope':'Only two specified local256/global512 M64/K624 GQA8 synthetic FW/VJP geometries on SM89. No density, wholemodel, quality or performance qualification.',
        'old_density_failures_preserved':True,'wholecycle_admission':False,'training_quality':'UNMEASURED',
        'worker_seconds':record['worker_seconds'],'queue_wall_seconds':receipt['wall_seconds'],'CPU_seconds':time.monotonic()-began}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    report=detailed(args.job);path=args.job/'independent-attention-geometry-readout-v2.json'
    with path.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'output':str(path.resolve()),'status':report['status']}))


if __name__=='__main__':main()
