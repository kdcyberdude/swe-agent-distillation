"""Regrade both closed policy prefixes and compare identical cold-start work."""
import json
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT,HERE,sha,save
from audit_prefix_replay import evaluate
from audit_partition import collector_closure
from inference_adk_readout_10m import boards,hardware
from inference_adk_31b_partition_screen import verify_placement

READER=r'''
import hashlib,json,pathlib,re
records=[]
pattern=re.compile(r"['\"]deterministic['\"]:\s*(True|False),\s*['\"]batch_invariant['\"]:\s*(True|False)")
for path in sorted(pathlib.Path('/cache').rglob('*.py')):
    if path.is_symlink() or path.stat().st_size>4*1024**2:continue
    text=path.read_text();matches=pattern.findall(text)
    if matches:records.append(dict(relative=str(path.relative_to('/cache')),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),kernel_policies=[dict(deterministic=a=='True',batch_invariant=b=='True') for a,b in matches]))
print(json.dumps(records))
'''


def policy(rows):
    assert len(rows)==6 and sorted(r['worker_rank'] for r in rows)==list(range(6))
    for row in rows:
        value=row['compiler_policy']
        assert type(value['deterministic']) is bool and value['batch_invariant'] is True and value['effective_deterministic'] is True
        assert value['global_deterministic'] is False and value['vllm_batch_invariant'] is False
        assert (value['deterministic_env'],value['batch_invariant_env'],value['vllm_batch_invariant_env'])==('1','1','0')
        assert value['model_dtype']=='torch.bfloat16'


def audit():
    jobs=[ROOT/('benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-policy-prefix-cold'+str(i)+'-20261018-v1') for i in (0,1)]
    if any(not (job/'receipt.json').exists() for job in jobs):
        print(json.dumps(dict(closed=False,pending=[job.name for job in jobs if not (job/'receipt.json').exists()])));return
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    reports={};responses={}
    for cold,job in enumerate(jobs):
        receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text());launch=json.loads((job/'launch.json').read_text())
        for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
        assert launch['source_sha256']==manifest['source_sha256'] and launch['gpus']==receipt['gpus']==list(range(6))
        path=HERE/('policy_prefix_cold'+str(cold)+'_spec_v1.json');assert sha(path)==manifest['source_sha256'][str(path)]
        spec=json.loads(path.read_text());assert 'compile_cache' not in spec
        location=job/'worker/campaign_location.json';run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
        if run is None:
            candidates=list((Path(spec['prepared'])/'runs').glob('*')) if (Path(spec['prepared'])/'runs').exists() else []
            assert len(candidates)<=1;run=candidates[0] if candidates else None
        report=dict(closed=True,receipt=receipt,diagnostic_complete=receipt['exit_code']==0,source_archives_verified=True,run=str(run) if run else None)
        if receipt['exit_code']==0:
            assert run is not None;report.update(evaluate(run,spec))
            for relative in ('native_policy/before.json','prefix_replay/placement_before.json','prefix_replay/placement_after.json','native_policy/after.json'):
                rows=json.loads((run/relative).read_text())['results'];policy(rows);verify_placement(rows,spec['pp_layer_partition'])
            report['all_worker_native_policy_verified']=True
            command=['docker','run','--rm','-i','--read-only','--network','none','--cpus','1','--memory','128m','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=',
                '--mount','type=bind,src='+str(run/'cache/vllm')+',dst=/cache,readonly','--entrypoint','/usr/bin/python3',spec['image'],'-']
            result=subprocess.run(command,input=READER,capture_output=True,text=True,timeout=45);assert result.returncode==0,result.stderr
            kernels=json.loads(result.stdout);assert kernels
            report['generated_kernel_policies']=kernels
            report['all_generated_kernel_policies_verified']=all(p['deterministic'] and p['batch_invariant'] for row in kernels for p in row['kernel_policies'])
            assert report['all_generated_kernel_policies_verified']
            report['collector_closure']=collector_closure(run/'performance')
            start,end=report['quality_start_monotonic'],report['quality_end_monotonic']
            report['power_energy']=boards(run/'performance/boards.csv',start,end,spec['serving_gpu_uuids']);report['hardware']=hardware(run/'performance',start,end,spec['serving_gpu_uuids'])
            report['observation_coverage_passed']=report['power_energy']['min_power_coverage']>=.995 and report['hardware']['all_six_DRAM_PCIe_coverage_passed']
            responses[cold]=[json.loads(line) for line in (run/'prefix_replay/responses.jsonl').read_text().splitlines()]
        else:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-16:])
        destination=HERE.parent/('policy_prefix_cold'+str(cold)+'_v1');retain(job,destination/'queue')
        if run is not None:retain(run,destination/'run')
        reports[str(cold)]=report
    comparisons=None
    if len(responses)==2:
        comparisons=[]
        for a,b in zip(responses[0],responses[1],strict=True):
            assert a['call']==b['call']
            ca,cb=a['reply']['choices'][0],b['reply']['choices'][0]
            comparisons.append(dict(call=a['call'],token_text_finish_identical=all(ca[k]==cb[k] for k in ('token_ids','text','finish_reason'))))
    passed=all(r['diagnostic_complete'] and r['all21_public_correct'] and r['all_prefixes_token_text_finish_identical'] and r['observation_coverage_passed'] for r in reports.values()) and comparisons is not None and all(r['token_text_finish_identical'] for r in comparisons)
    result=dict(closed=True,policy_prefix_screen_passed=passed,diagnostics=reports,cold_engine_comparisons=comparisons,
        prior_quality_failures_remain_failed=True,full_quality_qualified=False,sustained_50pct_qualified=False,
        scope='Two identical-placement private cold engines, unchanged original21-call prefix/natural stopping/public graders. Complete admitted source archives, actual four worker-policy snapshots per engine, generated kernel policy metadata and independent raw response regrade. Passing only screens this native policy; no causal proof, full-corpus/no-loss or performance promotion.',
        source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    save(HERE/'policy_prefix_closed_audit_v1.json',result);print(json.dumps(dict(closed=True,policy_prefix_screen_passed=passed,audit=str(HERE/'policy_prefix_closed_audit_v1.json'))))


if __name__=='__main__':audit()
