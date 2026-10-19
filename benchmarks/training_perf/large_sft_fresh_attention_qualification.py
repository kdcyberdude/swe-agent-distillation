"""Bounded two-architecture fixed-FP64 operation controller and closed reader."""
import argparse
import json
import math
from pathlib import Path
import signal
import subprocess
import sys

try:
    from . import large_sft_fresh_attention_probe as probe
except ImportError:
    import large_sft_fresh_attention_probe as probe

read=probe.metadata.read
sha=probe.metadata.sha


def write(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def validate_plan(plan):
    assert plan['worker_seconds']==520 and plan['devices']==[2,5] and plan['host_bound_GiB']==12
    assert len(plan['stage_plans'])==2 and plan['updates']==0
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    for card,reference in zip(plan['devices'],plan['stage_plans'],strict=True):
        assert sha(reference['path'])==reference['sha256']
        child=probe.validate_plan(read(reference['path']));assert child['physical_gpu']==card
    return plan


def controller(plan,output):
    validate_plan(plan);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_fresh_attention_qualification_v1',complete=False,passed=False,stages=[],
        source_sha256=plan['source_sha256'],updates=0,MFU_qualified=False,training_quality_qualified=False)
    signal.alarm(plan['worker_seconds']);write(output/'result.json',report)
    try:
        for card,reference in zip(plan['devices'],plan['stage_plans'],strict=True):
            destination=output/f'gpu{card}'
            run=subprocess.run([sys.executable,str(Path(probe.__file__).resolve()),'--plan',reference['path'],'--output',str(destination)],timeout=255)
            report['stages'].append(dict(physical_gpu=card,exit_code=run.returncode,path=str(destination/'result.json')))
            write(output/'result.json',report)
            assert run.returncode==0,'Fixed FP64 operation failed; later card not started'
            assert read(destination/'result.json')['passed']
        report.update(complete=True,passed=True)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);write(output/'result.json',report)


def stage(report,plan):
    policy=probe.metadata.oracle.PREDECLARED_POLICY;total=32212
    assert report['schema']=='large_sft_fresh_actual_global47_FP64_v1' and report['passed']
    assert report['physical_gpu']==plan['physical_gpu'] and report['tokens']==total
    assert report['source_sha256']==plan['source_sha256'] and report['original_FP64_policy']==policy
    assert report['additional_FP64_KV_groups']==[3]
    for key in ('all_output_and_gradient_blocks_exact','original_group0_FP64_passed','additional_group3_FP64_passed','full_zero_incoming_passed'):
        assert report[key] is True,key
    assert 0<report['peak_GPU_reserved_bytes']<=plan['GPU_cap_bytes']==12*2**30
    assert 0<report['peak_host_RSS_bytes']<=plan['host_cap_bytes']==12*2**30
    manifest=report['capture_manifest'];probe.metadata.validate_manifest(manifest)
    assert manifest['lineage']['capture_source']==plan['capture_source']
    assert report['original_initial_adapter_sha256']==manifest['lineage']['initial_adapter_sha256']
    assert 0<report['incoming_nonzero_elements']<=total*32*512
    assert report['actual_strides']=={name:meta['stride'] for name,meta in manifest['tensors'].items()}
    blocks=[(start,min(start+1024,total)) for start in range(0,total,1024)]
    expected=[]
    for arm in ('single_token_frame','single_token_zero'):
        expected.extend((arm,'Y',start,end) for start,end in blocks)
        expected.extend((arm,name,start,end) for start,end in reversed(blocks) for name in ('gQ','gK','gV'))
    checks=report['checks']
    assert [(row['arm'],row['name'],row['start'],row['end']) for row in checks]==expected and len(checks)==256
    for row in checks:
        zero=row['arm']=='single_token_zero' and row['name']!='Y'
        heads=4 if row['name'] in ('gK','gV') else 32
        assert row['elements']==(row['end']-row['start'])*heads*512
        assert row['finite'] and row['all_represented_bytes_equal'] and row['zero_incoming']==zero
        assert row['comparison']==('exact_zero' if zero else 'native_reference')
    assert set(report['arms'])=={'single_token_frame','single_token_zero'}
    assert all(arm['closed'] and arm['query_step']==256 and arm['token_packets']==[list(b) for b in blocks] for arm in report['arms'].values())
    assert set(report['FP64_checks'])=={'0','3'}
    for head in (0,3):
        row=report['FP64_checks'][str(head)]
        assert row['selection']==dict(positions=probe.metadata.oracle.positions(total),query_heads=list(range(head*8,(head+1)*8)),kv_heads=[head])
        names=('Y','gQ','gK','gV');metrics=row['metrics']
        assert set(metrics)==set(names)|{'actual_model_'+name for name in names}
        for name,metric in metrics.items():
            component=name.removeprefix('actual_model_')
            assert metric['policy_version']=='v3_predeclared_representation_excess'
            assert metric['finite'] and metric['passed']
            assert math.isfinite(metric['relative_L2']) and metric['relative_L2']<=policy['relative_L2_max'][component]
            assert math.isfinite(metric['max_representation_excess_over_RMS']) and metric['max_representation_excess_over_RMS']<=.25
            assert metric['significant_outlier_count']==metric['exact_zero_row_leakage_count']==0
    return dict(physical_gpu=plan['physical_gpu'],full_word_or_zero_checks=256,all_fixed_FP64_metrics=16,
        actual_model_selected_FP64_metrics=8,peak_GPU_reserved_bytes=report['peak_GPU_reserved_bytes'])


def closed(directory):
    directory=Path(directory);job,launch,receipt=(read(directory/name) for name in ('job.json','launch.json','receipt.json'))
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    assert launch['job_sha256']==sha(directory/'job.json') and launch['source_sha256']==job['source_sha256']
    for name,digest in job['source_sha256'].items():assert sha(directory/'sources'/digest)==digest,name
    path=job['command'][job['command'].index('--plan')+1];plan=read(directory/'sources'/job['source_sha256'][path])
    result=read(directory/'worker/result.json');assert result['complete'] and result['passed'] and result['updates']==0
    assert result['source_sha256']==plan['source_sha256']
    assert [row['physical_gpu'] for row in result['stages']]==[2,5] and all(row['exit_code']==0 for row in result['stages'])
    stages=[];evidence={}
    for record,reference in zip(result['stages'],plan['stage_plans'],strict=True):
        assert job['source_sha256'][reference['path']]==reference['sha256']
        child=read(directory/'sources'/reference['sha256']);output=Path(record['path'])
        assert output.resolve()==(directory/'worker'/f"gpu{record['physical_gpu']}"/'result.json').resolve()
        stages.append(stage(read(output),child));evidence[str(output)]=sha(output)
    return dict(schema='large_sft_fresh_attention_readout_v1',complete=True,passed=True,stages=stages,
        full_word_or_zero_checks=512,all_fixed_FP64_metrics=32,actual_model_selected_FP64_metrics=16,
        both_architectures_fixed_FP64_and_actual_model_samples_passed=True,evidence_sha256=evidence,
        job=dict(path=str(directory/'job.json'),sha256=sha(directory/'job.json')),
        original_FP64_policy=probe.metadata.oracle.PREDECLARED_POLICY,arithmetic_scope='Captured global47/Doc2 BF16 inputs and incoming; all legal keys/contributing rows in KV groups0/3; full32head token-frame words and zero incoming.',
        MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('controller','readout'),default='controller')
    parser.add_argument('--plan',type=Path);parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.mode=='controller':controller(read(args.plan),args.output)
    else:
        with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
