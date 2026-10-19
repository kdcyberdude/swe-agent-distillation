"""Prepare one bounded native-model completion-observer proof; never600s."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys

from prepare_partition import ROOT, HERE, PERF, sha, save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_cast_sustained as controller


def prepare(admit):
    installed=HERE/'prefill_completion_installed_CPU_v1.json'
    assert json.loads(installed.read_text())['passed']
    spec=json.loads((HERE/'cast_quality_shard01_offset000_v3_spec.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/completion_observer_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module'):
        source=Path(spec[key]);target=bundle/source.name;copy(source,target);spec[key]=str(target)
    for name in ('inference_31b_policy_witness.py','inference_adk_qat_attention_probe.py'):
        copy(PERF/name,bundle/name)
    for key,name in (('completion_scheduler_module','inference_31b_completion_scheduler.py'),
                     ('completion_ledger_module','inference_adk_prefill_completion.py'),('flops_module','inference_adk_flops.py')):
        source=PERF/name;target=bundle/name;copy(source,target);spec[key]=str(target);spec[key+'_sha256']=sha(target)
    driver=PERF/'inference_adk_31b_cast_sustained.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),completion_window_seconds=12)
    spec['overrides']['port']=20580
    with socket.socket() as probe:probe.bind(('127.0.0.1',20580))
    spec['contract']=('One bounded native-model completion observation proof only. No600s qualification. '
        'Same officialQAT/BF16activation+KV/native1Kcap/2048capacity/32K/APCoff/greedy42/TP1PP6DP1/partition12,12,8,9,7,12/.8/maxseq6/V2/seven slots/cast-preservation1,otherinvariance0. '
        'Exact leasedUUIDs0-5,GPU6excluded. Original six31489-token retrieval12-17/natural128cap, serial B1. '
        'Predetermined six-response warmup, then prospective12s window cycling fixed six prompts; finish natural straddling response. '
        'No answer/label/reference continuation enters prompts. Every original public/frozen token/text/finish/top5/logprob5e-4 gate applies, first loss stops and all partial bytes retained. '
        'Source-pinned native engine awaits model future before completion callback. Track each uncached original prompt query once; decode/head/extra async queries excluded from conservative prefill numerator. '
        'Only completed chunks fully within the fixed window earn lower credit; overlapping chunks bound prefill above, no work prorating. '
        'Four observer plus two controller CPU regressions and installed native source/API check precede GPU proof. '
        'The existing21 near32K/30 canary/174 full-corpus first responses do not validate this observer on actual GPU execution. '
        'Expected35-55s postready plus130-160s cold/cleanup,450s hardbound,22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5. '
        'Native660s hardware coverage plus separate whole cold-model six-board NVML. Independent actual query completeness/source/UUID/policy/counter/public-repeat audit required. '
        'All1501/all1458 full quality remains incomplete and mandatory before600s mode. No automatic successor or promotion.')
    cache=controller.contract(spec);sys.path.insert(0,str(prepared))
    loader=importlib.util.spec_from_file_location('completion_benchmark_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True)
    command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    assert (config['context_length'],config['tensor_parallel'],config['pipeline_parallel'],config['data_parallel'],config['minutes'])==(32768,1,6,1,10)
    assert config['vllm_extra_args']==spec['overrides']['vllm_extra_args']+['--scheduler-cls','inference_31b_completion_scheduler.CompletionBudgetScheduler','--worker-extension-cls',controller.quality.policy.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    for key,value in controller.quality.policy.POLICY.items():assert command.count(key+'='+value)==1
    cpu=HERE/'completion_observer_CPU_v1.json';save(cpu,dict(passed=True,CPU_regressions=6,actual_frozen_launch_checked=True,GPU_devices=0,model_startups=0,command=command))
    path=HERE/'completion_observer_spec_v1.json';save(path,spec)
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
    sources.update((path,cpu,installed,Path(__file__).resolve(),ROOT/'benchmarks/gpu_setup/run.py'))
    for key in ('quality_admission','full_quality_plan'):sources.add(Path(spec[key]))
    for name in ('test_inference_adk_prefill_completion.py','test_inference_31b_completion_scheduler.py','test_inference_adk_31b_cast_sustained.py'):
        sources.add(PERF/name)
    job=dict(label='adk-31b-completion-observer-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=450,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'completion_observer_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        for audit in HERE.glob('cast_quality_shard*_closed_audit_v*.json'):
            assert not json.loads(audit.read_text())['native_correct_candidate_incorrect']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,window_seconds=12,CPU_regressions=6)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
