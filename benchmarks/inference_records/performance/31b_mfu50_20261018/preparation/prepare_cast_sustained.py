"""Freeze a provisional600s near32K speed diagnostic after actual GPU observation."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_cast_sustained as controller


def prepare(admit):
    proof=HERE/'completion_observer_closed_audit_v1.json';assert json.loads(proof.read_text())['completion_observer_qualified']
    coverage=HERE/'cast_quality_coverage_after181_v1.json';cost=HERE/'sustained_diagnostic_cost_decision_CPU_v1.json'
    assert json.loads(cost.read_text())['bounds']['measurement_seconds']==600
    spec=json.loads((HERE/'completion_observer_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_sustained_diagnostic_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module',
                'completion_scheduler_module','completion_ledger_module','flops_module'):
        source=Path(spec[key]);assert sha(source)==spec[key+'_sha256'];target=bundle/source.name;copy(source,target);spec[key]=str(target)
    for name in ('inference_31b_policy_witness.py','inference_adk_qat_attention_probe.py'):
        copy(PERF/name,bundle/name)
    driver=PERF/'inference_adk_31b_cast_sustained.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),completion_window_seconds=600,
        full_quality_coverage=str(coverage),full_quality_coverage_sha256=sha(coverage),provisional_sustained_diagnostic=True,
        completion_observer_proof=str(proof),completion_observer_proof_sha256=sha(proof),cost_decision=str(cost),cost_decision_sha256=sha(cost))
    spec['overrides']['port']=20582
    with socket.socket() as probe:probe.bind(('127.0.0.1',20582))
    spec['contract']=('One provisional continuous600s near32K performance diagnostic, all ten fixed60s windows including waits; not final quality/promotion. '
        'Actual12s GPU observer independently passes418 completed model steps/10 natural public+frozen replies/all-six counter, power and whole-job coverage; conservative prompt-only lowerMFU50.3207%. '
        'Candidate short51.5806% has only1.58pp margin; remaining1320 quality cases cost roughly2.5h generation before cold starts. The bounded600s screen tests sustained clock/thermal behavior first. '
        'Bind181 unique independently qualified first responses/no new original-correct losses to this exact image/config/checkpoint/partition. All1501/all1458 correctness obligations remain mandatory for final success. '
        'Same officialQAT/BF16activation+KV/native1Kcap/2048capacity/32K/APCoff/greedy42/TP1PP6DP1/partition12,12,8,9,7,12/.8/maxseq6/V2/seven slots/cast-preservation1,otherinvariance0. '
        'Exact canonicalUUIDs0-5,GPU6excluded. Original six31489-token retrieval12-17/natural128cap/serialB1; predetermined six-response warmup then fixed cycle, finish natural straddling final response. '
        'No answers/labels/reference continuation in prompts. Every original public answer and same-engine token/text/finish/top5/logprob5e-4 gate remains unchanged; stop first loss and retain partial attempts. '
        'Source-pinned unchanged native scheduling/model futures; unique uncached original prompt matrix work only. Decode/head/extra async/padding excluded from conservative lower numerator. '
        'Whole chunks fully contained earn lower credit; overlapping chunks only bound prefill above. Report fixed600/all ten minutes with actual six-board DRAM/PCIe/power, no extrapolation. '
        'Native postready660s collectors plus separate cold model launch-through-cleanup six-board NVML. Actual PP-rank/UUID/PID/policy/all60layers verified. '
        'Ten CPU regressions across observer/updated controller/quality admission, prior installed native API/frozen-launch checks; no arithmetic change. '
        'Expected760-900s wholejob,1100s queue hardbound,22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5. Independent completed-work/quality/counter/energy/source audit required. '
        'Provisional speed can pass while full quality is incomplete; never relabel it final, nativeSWE, full32768 occupancy or long-generation MFU. No automatic successor.')
    cache=controller.contract(spec);sys.path.insert(0,str(prepared))
    loader=importlib.util.spec_from_file_location('cast_sustained_benchmark_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    assert (config['context_length'],config['tensor_parallel'],config['pipeline_parallel'],config['data_parallel'],config['minutes'])==(32768,1,6,1,10)
    assert config['vllm_extra_args']==spec['overrides']['vllm_extra_args']+['--scheduler-cls','inference_31b_completion_scheduler.CompletionBudgetScheduler','--worker-extension-cls',controller.quality.policy.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    for key,value in controller.quality.policy.POLICY.items():assert command.count(key+'='+value)==1
    cpu=HERE/'cast_sustained_diagnostic_CPU_v1.json';save(cpu,dict(passed=True,CPU_regressions=10,actual_frozen_launch_checked=True,
        actual181_case_admission=controller.verify_quality_coverage(spec),GPU_devices=0,model_startups=0,command=command))
    path=HERE/'cast_sustained_diagnostic_spec_v1.json';save(path,spec)
    sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py',PERF/'inference_31b_completion_scheduler.py',PERF/'inference_31b_cast_policy_witness.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dependency=PERF/(module.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update((path,cpu,proof,coverage,cost,Path(__file__).resolve(),ROOT/'benchmarks/gpu_setup/run.py',
        HERE/'sustained_diagnostic_quality_admission_CPU_v1.json',HERE/'prefill_completion_installed_CPU_v1.json'))
    for key in ('quality_admission','full_quality_plan'):sources.add(Path(spec[key]))
    for name in ('test_inference_adk_prefill_completion.py','test_inference_31b_completion_scheduler.py','test_inference_adk_31b_cast_sustained.py','test_inference_adk_sustained_quality_admission.py'):
        sources.add(PERF/name)
    job=dict(label='adk-31b-cast-sustained-diagnostic-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=1100,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'cast_sustained_diagnostic_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert not any(label.startswith('adk-31b-') for label in state['running']+state['pending'])
        for audit in HERE.glob('cast_quality_shard*_closed_audit_v*.json'):
            assert not json.loads(audit.read_text())['native_correct_candidate_incorrect']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,window_seconds=600,full_quality_qualified=False,CPU_regressions=10)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
