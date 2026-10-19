"""Freeze one quality-only30-response canary for the short-passing1K candidate."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
import inference_adk_31b_budget_canary as controller
from gpu_queue import validate


def prepare(admit):
    spec=json.loads((HERE/'prefill_budget_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/budget_natural_canary_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==digest
        else:shutil.copyfile(source,target)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module'):
        source=Path(spec[key]);target=bundle/source.name
        if target.exists():assert sha(target)==sha(source)
        else:shutil.copyfile(source,target)
        spec[key]=str(target)
    driver=PERF/'inference_adk_31b_budget_canary.py';proof=HERE/'prefill_budget_closed_audit_v1.json'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        budget_short_screen=str(proof),budget_short_screen_sha256=sha(proof));spec['overrides']['port']=20357
    spec['contract']=('Quality-only next step for the native1K/12,12,8,9,7,12 partition candidate. '
        'Prior21 retrieval responses pass original public and same-engine frozen gates. Candidate interval51.667% referenceMFU '
        'has complete six-GPU DRAM/PCIe/power; first2K control also complete. The whole three-phase energy gate remainsFAILED '
        'because final2K control lacks~0.28s of power-boundary samples. Do not promote or rewrite that gate. '
        'This quality-only admission requires the independently verified candidate interval, not a claim the full performance target passed. '
        '15 original B1 correct cases twice, serial, including GSM85/408/340 plus GSM828-833 and HumanEval126-131. '
        'Preserve original prompts/greedy42/natural512 or1024 caps, no answers/tests inHTTP. Exact B1 output reuses original grade; '
        'changed math/code is regraded with unchanged host-side public graders. Stop on first correct-case loss or unstable repeat. '
        'OriginalQAT/BF16/KV/TP1PP6/DP1/UUIDs/.8/maxseq6/2048engine+1024effectivebudget/APCoff/32K/V2/seven slots. '
        'Read-only all60-layer witnesses and actual1K singleton batches required. Work interval explicitly recorded; '
        'wait for actual post-work board samples for allsix without extrapolation. '
        '30 canary responses cannot replace full1501/all1458-correct no-loss or600s sustained tests. No automatic GPU successor. '
        'Expected350-500s including cold compile/8276 reference outputtokens/grading;900sbound/22CPU195GiBhost/Docker16CPU64GiB/'
        'exclusiveGPUs0-5/GPU6excluded. Cheaper retrieval-only evidence does not cover original math/code regressions.')
    cache=controller.contract(spec);sys.path.insert(0,str(prepared))
    loader=importlib.util.spec_from_file_location('budget_canary_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.target.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
    assert config['vllm_extra_args'][:-4]==spec['overrides']['vllm_extra_args']
    assert config['vllm_extra_args'][-4:]==['--scheduler-cls','inference_31b_prefill_budget.BudgetScheduler','--worker-extension-cls','inference_31b_partition_witness.PartitionWitness']
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12' in command
    assert config['context_length']==32768 and config['pipeline_parallel']==6 and config['tensor_parallel']==1
    cpu=HERE/'budget_canary_CPU_v1.json';save(cpu,dict(passed=True,controller_CPU_cases=3,power_tail_CPU_cases=3,actual_frozen_launch_checked=True,
        candidate_interval_coverage_required=True,prior_full_three_phase_energy_gate_remains_failed=True,
        model_startups=0,HTTP_requests=0,source_sha256=sha(driver)))
    path=HERE/'budget_canary_spec_v1.json';save(path,spec);sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'inference_31b_partition_witness.py',PERF/'inference_31b_prefill_budget.py',
        PERF/'test_inference_adk_31b_budget_canary.py',PERF/'test_inference_adk_power_tail.py',ROOT/'benchmarks/gpu_setup/run.py',
        proof,path,cpu,HERE/'prepare_partition.py',Path(__file__).resolve()])
    job=dict(label='adk-31b-native1k-natural-canary-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'budget_canary_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,source_pins=len(sources),natural_responses=30,full_quality_qualified=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
