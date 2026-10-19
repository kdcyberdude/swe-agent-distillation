"""Freeze matched original/heterogeneous full-prefix replays after standalone controls."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
import inference_adk_31b_prefix_replay as controller
from gpu_queue import validate


def prepare(admit):
    standalone=HERE/'partition_quality_closed_audit_v1.json';proof=json.loads(standalone.read_text())
    assert all(v['diagnostic_complete'] for v in proof['diagnostics'].values()) and not proof['placement_regression_reproduced']
    driver=PERF/'inference_adk_31b_prefix_replay.py';manifests=[]
    for name,port in [('heterogeneous',20365),('original',20367)]:
        spec=json.loads((HERE/('partition_quality_'+name+'_spec_v1.json')).read_text());prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/prefix_replay_'+name+'_v1');prepared.mkdir(exist_ok=True)
        for relative,digest in spec['prepared_sources_sha256'].items():
            source=Path(spec['prepared'])/relative;assert sha(source)==digest;target=prepared/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha(target)==digest
            else:shutil.copyfile(source,target)
        bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
        for key in ('scheduler_module','partition_witness_module','budget_scheduler_module'):
            source=Path(spec[key]);target=bundle/source.name
            if target.exists():assert sha(target)==sha(source)
            else:shutil.copyfile(source,target)
            spec[key]=str(target)
        spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver));spec['overrides']['port']=port
        spec['contract']=('Matched original seven-request prefix replay, '+name+' nativePP placement '+','.join(map(str,spec['pp_layer_partition']))+'. '
            'Three whole prefixes in1K/2K/1K order, each GSM85/408/340/828-831, no warmup before first original prefix. '
            'All21 original prompts/greedy42/natural512caps/serialglobalB1, original1458-correct reference and host public numeric grader. '
            'Record all21 causal observations including wrong answers; this does not relax the original failed canary or establish candidate qualification. '
            'First seven payloads exactly reproduce the failed canary prefix. Short prompts all<1K and actual batches strictly<1K required. '
            'OriginalQAT/BF16activation+KV/TP1PP6/DP1/canonicalUUIDs/.8/maxseq6/2048capacity/APCoff/32K/V2/seven slots; native allocator/KV/results/kernels unchanged. '
            'Read-only60-layer witnesses, zero cache/preemption and actual post-end six-board samples required. '
            'Two fresh engines needed because placement is fixed at startup; standalone831 passed and omitted six prior calls, leaving history/engine-state unresolved. '
            'Expected300-380seconds each including cold compile;21x512=10752maximum generatedtokens,900secondhardbound/22CPU195GiBhost/Docker16CPU64GiB/'
            'exclusiveGPUs0-5/GPU6excluded. FIFO after current owners/priority work. No MFU/full1501/600s claim or automatic successor.')
        cache=controller.diagnostic.contract(spec);sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('prefix_CPU_'+name,prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
        controller.diagnostic.canary.target.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image'];config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
        directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
        assert config['vllm_extra_args'][:-4]==spec['overrides']['vllm_extra_args'] and config['vllm_extra_args'][-4:]==['--scheduler-cls','inference_31b_prefill_budget.BudgetScheduler','--worker-extension-cls','inference_31b_partition_witness.PartitionWitness']
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION='+','.join(map(str,spec['pp_layer_partition'])) in command
        assert config['context_length']==32768 and config['pipeline_parallel']==6 and config['tensor_parallel']==1
        cpu=HERE/('prefix_replay_'+name+'_CPU_v1.json');save(cpu,dict(passed=True,controller_tests=2,actual_frozen_launch_checked=True,model_startups=0,HTTP_requests=0,
            unchanged_scheduler_installed_CPU_sha256=sha(HERE/'prefill_budget_installed_CPU_v1.json'),source_sha256=sha(driver)))
        path=HERE/('prefix_replay_'+name+'_spec_v1.json');save(path,spec);sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
        while pending:
            source=pending.pop()
            if source in sources:continue
            sources.add(source)
            for node in ast.walk(ast.parse(source.read_text())):
                modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
                for module in modules:
                    dependency=PERF/(module.split('.')[0]+'.py')
                    if dependency.exists():pending.append(dependency)
        sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'inference_31b_partition_witness.py',PERF/'inference_31b_prefill_budget.py',PERF/'test_inference_adk_31b_prefix_replay.py',
            ROOT/'benchmarks/gpu_setup/run.py',standalone,HERE/'budget_canary_failure_recovery_v1.json',path,cpu,HERE/'prefill_budget_installed_CPU_v1.json',HERE/'prepare_partition.py',Path(__file__).resolve()])
        job=dict(label='adk-31b-prefix-replay-'+name+'-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
        validate(job);manifest=HERE/('prefix_replay_'+name+'_job_v1.json');save(manifest,job);manifests.append(manifest)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        for path in manifests:subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(path)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,responses_per_engine=21,manifests=list(map(str,manifests)))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
