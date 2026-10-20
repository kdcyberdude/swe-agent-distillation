"""Independently close the predeclared native A/A or prospective MTP1 quality/energy run."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess

from inference_adk_prefix_cache_readout import summarize
from inference_adk_qat_mtp1_head_quality_energy import validate_head as validate_mtp1
from inference_adk_qat_quality import COUNTS
from inference_adk_qat_quality_benchmark_gate import assess

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def audit_energy(job):
    from gpu_queue import UUIDS
    from inference_adk_quality_energy import bounds
    manifest=read(job/'job.json')
    path=job/'whole_job_energy/energy.json';report=read(path)
    raw=[json.loads(line) for line in (job/'whole_job_energy/counter_samples.jsonl').read_text().splitlines()]
    expected=manifest['source_sha256'][str(ROOT/'benchmarks/training_perf/inference_adk_quality_energy.py')]
    assert report['source_sha256']==expected
    assert report['controller_completed'] is True and report['error_type'] is None
    assert raw==report['samples'] and len(raw)==4
    fresh=bounds(raw,report['start_monotonic'],report['end_monotonic'],UUIDS)
    assert fresh['valid'] and all(report[key]==value for key,value in fresh.items())
    assert 0<fresh['seconds']<=read(job/'receipt.json')['wall_seconds']
    return fresh


def run(prep,output):
    assert prep.parent==HERE and prep.name in ('quality_native_AA_head_FP32_goal45_v502_cache','quality_MTP1_head_FP32_mem96_goal45_v502_cache')
    output.mkdir(parents=True)
    gpu=read(prep/'job.json');job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/gpu['label']
    namespace=runpy.run_path(str(HERE/'audit_quality_v705.py'));result=namespace['audit'](job)
    spec=read(prep/'run_spec.json');run_dir=Path(result['run']);record=Path(spec['records'])/run_dir.name
    for name in ('receipt.json','log.txt'):shutil.copyfile(job/name,record/name)
    for path,item in read(record/'hardware_artifact_manifest.json').items():
        assert Path(path).stat().st_size==item['bytes'] and sha(path)==item['sha256']
    path=run_dir/'performance/quality_prefix_cache.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    cache=summarize(rows,rows[0]['before']['monotonic_ns']/1e9-1e-6,rows[-1]['after']['monotonic_ns']/1e9+1e-6)
    assert cache['APC_enabled_all_six'] and cache==read(run_dir/'performance/quality_prefix_cache_readout.json')
    target=record/'prefix_cache';target.mkdir()
    for name in ('quality_prefix_cache.jsonl','quality_prefix_cache_readout.json'):
        shutil.copyfile(run_dir/'performance'/name,target/name)
    energy=audit_energy(job)
    assert energy['seconds']>=read(run_dir/'functional/summary.json')['wall_seconds']
    shutil.copytree(job/'whole_job_energy',record/'whole_job_energy')
    result['whole_job_energy']=energy
    result['energy_artifact_sha256']={str(path.relative_to(job)):sha(path)
        for path in sorted((job/'whole_job_energy').iterdir()) if path.is_file()}
    candidate=spec['quality']['mode']=='candidate'
    if candidate:
        validate_mtp1(spec)
        actual=read(record/'server_config.json');command=actual['server_command']
        assert command[command.index('--dtype')+1]=='bfloat16'
        assert command[command.index('--max-model-len')+1]=='32768'
        assert json.loads(command[command.index('--hf-overrides')+1])==dict(head_dtype='float32',text_config=dict(head_dtype='float32'))
        assert actual['gpu_memory_utilization']==.96
        assert float(command[command.index('--gpu-memory-utilization')+1])==.96
        assert json.loads(command[command.index('--speculative-config')+1])==dict(
            method='mtp',model='/assistant',num_speculative_tokens=1,quantization=None,rejection_sample_method='standard')
        native=record/'vllm_native.log'
        if not native.exists():
            original=run_dir/'tmp'/Path(actual['native_server_log_path']).name
            payload=subprocess.check_output(['docker','run','--rm','--pull=never','--runtime=runc','--network=none',
                '--read-only','--cap-drop=ALL','--cpus=1','--memory=128m','--pids-limit=32',
                '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
                '--mount',f'type=bind,src={original},dst=/native,readonly','--entrypoint=/bin/cat',
                spec['image_id'],'/native'],timeout=30)
            native=record/'vllm_native_recovered.log'
            with native.open('xb') as stream:stream.write(payload)
        policies={}
        for kind in ('native_prefill_reuse_policy','native_query5_reuse_policy'):
            values=[json.loads(line[line.index('{'):]) for line in native.read_text().splitlines() if kind in line]
            assert len(values)==len({row['pid'] for row in values})==6
            policies[kind]=values
        for row in policies['native_prefill_reuse_policy']:
            assert row['default_enabled'] and row['query_tile']==32
            assert row['source_sha256']==spec['prepared_sources_sha256']['inference_adk_qat_prefill_worker.py']
        for row in policies['native_query5_reuse_policy']:
            assert row['default_enabled'] and row['eligible_capability']==[12,0]
            for field,name in [('source_sha256','inference_adk_qat_mtp_query5_worker.py'),
                               ('policy_source_sha256','inference_adk_qat_query5_policy.py'),
                               ('helper_sha256','inference_adk_qat_query5_tile.py')]:
                assert row[field]==spec['prepared_sources_sha256'][name]
        result.update(matching_MTP1_input_and_joint_witness_verified=True,actual_startup_headers=policies,
                      native_log_sha256=sha(native))
    else:
        frozen=spec['prospective_quality_diagnostic_reference'];assert frozen['replace_reference'] is False
        assert sha(frozen['path'])==frozen['sha256']
        reference={(row['dataset'],row['index']):row for row in map(json.loads,Path(frozen['path']).read_text().splitlines())}
        outputs=[json.loads(line) for line in Path(result['outputs']).read_text().splitlines()]
        pairs=[dict(dataset=row['dataset'],index=row['index'],passed=row['passed'],
                    reference_passed=reference[row['dataset'],row['index']]['passed']) for row in outputs]
        result['native_AA_vs_original_diagnostic']=assess(pairs,COUNTS)
        result['native_AA_can_replace_reference']=False
    result.update(prefix_cache=cache,whole_job_seconds=read(job/'receipt.json')['wall_seconds'],
        source_sha256=sha(Path(__file__)),candidate_frozen_benchmark_and_numerical_passed=bool(candidate and result['paired_quality_passed']),
        limitations='Original frozen1501functional proxies and numerical/source checks only. Native A/A is a '
            'diagnostic observed repeat and never replaces the higher original reference. Original paired '
            'population uncertainty stays separate. No ADK task accuracy, uniform usefulfull32K occupancy, '
            'continuous600s/all-ten-minute>45% or equivalent-quality whole-job performance qualification.')
    for path in (prep/'closed_audit_goal45_v502_cache.json',record/'closed_audit_goal45_v502_cache.json',output/'completion.json'):
        with path.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('passed','mode','scores','paired_quality_passed','candidate_frozen_benchmark_and_numerical_passed')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prep',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.prep,args.output)
