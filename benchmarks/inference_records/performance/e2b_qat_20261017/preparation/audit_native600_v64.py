"""Close the native600s diagnostic, checking original work and CPU/token witnesses."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/native_b128_ram188_CPU_tokens_w240_m600_v64'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-native-b128-api6-ram188-CPU-tokens-w240-m600-20261017-v64'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_qat_readout import analyze,step_work
from inference_adk_qat_host_readout import summarize


def read(p):return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


if __name__=='__main__':
    report=analyze(JOB)
    run=Path(report['run']);spec=read(PREP/'run_spec.json')
    retained=Path(spec['records'])/run.name
    hardware=read(retained/'hardware_artifact_manifest.json')
    assert all(Path(p).stat().st_size==v['bytes'] and sha(Path(p))==v['sha256'] for p,v in hardware.items())
    w=read(run/'performance/window.json');begin,end=w['start_monotonic'],w['end_monotonic']
    assert end-begin==600 and w['warmup_seconds']==240
    m=read(JOB/'worker/measurement.json')
    assert step_work(run,begin,end)==m['step_work']
    assert len(m['step_work']['one_minute_MFU_bounds'])==10
    config=read(run/'config.json')
    assert '--profiler-config' not in config['vllm_extra_args']
    assert config['observe_serving_cpu'] and config['trace_provider_token_ids']
    assert not config.get('isolate_actor_cpus') and config['memory_gib']==188
    hosts=[json.loads(l) for l in (run/'performance/host_resources.jsonl').read_text().splitlines()]
    hosts=[r for r in hosts if begin<=r['monotonic_ns']/1e9<=end]
    cpu=summarize(hosts,read(run/'server_processes.json')['processes'])
    counts=collections.Counter();kinds=collections.Counter();lengths=[];monitors=[]
    # Only provider metadata and context monitors are read; no grader/reference data.
    for folder in ('episodes','prior_attempts'):
        for p in (run/folder).rglob('provider_calls.jsonl'):
            starts={}
            for line in p.read_text().splitlines():
                r=json.loads(line)
                if r['type']=='start':
                    assert r['call_id'] not in starts
                    starts[r['call_id']]=r
                elif r['type']=='finish' and 'token_trace_valid' in r:
                    counts['attempts']+=1
                    start=starts[r['call_id']]
                    assert start['parameters']['extra_body']['return_token_ids'] is True
                    if not r['token_trace_valid']:
                        counts['invalid']+=1
                        continue
                    prompt,output=r['prompt_token_ids'],r['output_token_ids']
                    assert len(prompt)==start['prompt_tokens']==r['usage']['prompt_tokens']>=8192
                    assert len(output)==r['usage']['completion_tokens']
                    assert all(type(t) is int and t>=0 for t in prompt+output)
                    assert len(prompt)+len(output)<=32768
                    assert r['finished_ns']>=start['model_started_ns']
                    counts['valid']+=1;kinds[start['call_kind']]+=1
                    lengths.append(dict(prompt=len(prompt),output=len(output)))
                    counts['valid_in_window']+=begin<=r['finished_ns']/1e9<=end
        for p in (run/folder).rglob('compaction_monitor.jsonl'):
            monitors.extend(r for l in p.read_text().splitlines() if begin<=(r:=json.loads(l))['monotonic_ns']/1e9<=end)
    summaries=[r for r in monitors if r['type']=='summary_completed']
    assert len(summaries)==m['observed_completed_summaries']
    assert sum(r['type']=='context_failure' for r in monitors)==m['observed_context_failures']
    report.update(hardware_artifacts_verified=len(hardware),host=cpu,
        verified_summary_count=len(summaries),token_metadata=dict(counts,call_kinds=dict(kinds),lengths=lengths,
            scope='At most one eligible call per actor attempt. Whole-campaign metadata counts include warm-up and cleanup. '
            'This is a selected long-call corpus, not coverage of every call or an accuracy evaluation.'),
        PCIe_and_DRAM_per_GPU={k:v['metrics'] for k,v in m['hardware']['per_gpu'].items()},
        hardware_coverage=m['hardware']['all_six_DRAM_PCIe_coverage_passed'],
        power_coverage=m['power_energy']['min_power_coverage'],
        useful_step_work=m['step_work'],paired_quality_passed=False,
        qualification='Native600s benchmark with useful-step, CPU, token metadata, power and bandwidth observations. '
            'No Torch trace. Original sampler/QAT/BF16/32K retained. Paired quality remains inconclusive; '
            'no nonzero accuracy loss allowance has been adopted.',
        audit_sources_sha256={str(p):sha(p) for p in [Path(__file__),
            ROOT/'benchmarks/training_perf/inference_adk_qat_host_readout.py',
            ROOT/'benchmarks/training_perf/test_inference_adk_qat_host_readout.py',
            BASE/'preparation/host_CPU_readout_v68_CPU.txt']})
    for name in ('receipt.json',):
        target=retained/name
        if target.exists():assert target.read_bytes()==(JOB/name).read_bytes()
        else:shutil.copyfile(JOB/name,target)
    target=PREP/'closed_audit.json';assert not target.exists()
    target.write_text(json.dumps(report,indent=2)+'\n')
    shutil.copyfile(target,retained/target.name)
    print(json.dumps(dict(metrics=report['metrics'],host={k:v for k,v in cpu.items() if k not in ('per_process','scope')},
        source_pins_verified=report['source_pins_verified'],hardware_artifacts_verified=len(hardware),
        token_metadata={k:v for k,v in report['token_metadata'].items() if k!='lengths'}),indent=2))
