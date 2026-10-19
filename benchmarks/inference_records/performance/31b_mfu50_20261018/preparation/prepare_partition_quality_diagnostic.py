"""Freeze two bounded matched case831 diagnostics after the first public loss."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
import inference_adk_31b_partition_quality_diagnostic as controller
from gpu_queue import validate


def prepare(admit):
    failure=HERE/'budget_canary_failure_recovery_v1.json';proof=json.loads(failure.read_text())
    assert proof['first_original_correct_loss']==dict(dataset='gsm8k',index=831) and not proof['short_canary_passed']
    original=json.loads((HERE/'budget_canary_spec_v1.json').read_text());driver=PERF/'inference_adk_31b_partition_quality_diagnostic.py';manifests=[]
    for name,counts,port in [('heterogeneous',[12,12,8,9,7,12],20359),('original',[10]*6,20361)]:
        spec=json.loads(json.dumps(original));prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/partition_quality_'+name+'_v1');prepared.mkdir(exist_ok=True)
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
        spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),pp_layer_partition=counts,
            quality_failure=str(failure),quality_failure_sha256=sha(failure));spec['overrides']['port']=port
        spec['contract']=('Causal diagnostic after preserved original-correct GSM831 loss. '+name+' placement '+','.join(map(str,counts))+'. '
            'Fresh native engine; four original case831 responses in2K/1K/2K/1K order, same149-token input, natural512cap/greedy42, '
            'serial globalB1. Labels stay host-side. Record allfour even if wrong to distinguish the budget from placement; no candidate gate is relaxed. '
            'Actual loaded60 layers/native singleton/seven slots/cache0/preempt0 and all scheduled batches strictly below1K required. '
            'OriginalQAT/BF16/KV/TP1PP6/DP1/GPUUUIDorder/.8/maxseq6/2048capacity/APCoff/32K/V2 unchanged. '
            'Read-only worker placement and actual post-work board-tail samples required. Original canary remainsFAILED. '
            'No MFU/fullquality/sustained claim and no automatic GPU successor. Each diagnostic expected160-250seconds including cold compilation, '
            'four capped outputs at most2048tokens;600secondhardbound/22CPU195GiBhost/Docker16CPU64GiB/exclusiveGPUs0-5/GPU6excluded. '
            'Two engines are necessary because nativePP placement is fixed at startup; retained cross-engine baseline cannot isolate today\'s failure.')
        cache=controller.contract(spec);sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('diagnostic_'+name,prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
        controller.canary.target.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image'];config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
        directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
        assert config['vllm_extra_args'][:-4]==spec['overrides']['vllm_extra_args']
        assert config['vllm_extra_args'][-4:]==['--scheduler-cls','inference_31b_prefill_budget.BudgetScheduler','--worker-extension-cls','inference_31b_partition_witness.PartitionWitness']
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION='+','.join(map(str,counts)) in command
        assert config['context_length']==32768 and config['pipeline_parallel']==6 and config['tensor_parallel']==1
        cpu=HERE/('partition_quality_'+name+'_CPU_v1.json');save(cpu,dict(passed=True,controller_CPU_tests=2,recovery_CPU_tests=2,actual_frozen_launch_checked=True,
            layer_partition=counts,model_startups=0,HTTP_requests=0,source_sha256=sha(driver)))
        path=HERE/('partition_quality_'+name+'_spec_v1.json');save(path,spec);sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
        while pending:
            source=pending.pop()
            if source in sources:continue
            sources.add(source)
            for node in ast.walk(ast.parse(source.read_text())):
                names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
                for module in names:
                    dependency=PERF/(module.split('.')[0]+'.py')
                    if dependency.exists():pending.append(dependency)
        sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'inference_31b_partition_witness.py',PERF/'inference_31b_prefill_budget.py',
            PERF/'test_inference_adk_31b_partition_quality_diagnostic.py',PERF/'test_inference_adk_31b_budget_canary_recovery.py',ROOT/'benchmarks/gpu_setup/run.py',
            failure,path,cpu,HERE/'prepare_partition.py',HERE/'recover_budget_canary.py',Path(__file__).resolve()])
        job=dict(label='adk-31b-831-placement-'+name+'-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=600,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
            source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
        validate(job);manifest=HERE/('partition_quality_'+name+'_job_v1.json');save(manifest,job);manifests.append(manifest)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        for path in manifests:subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(path)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,manifests=list(map(str,manifests)),responses_per_engine=4,full_quality_qualified=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
