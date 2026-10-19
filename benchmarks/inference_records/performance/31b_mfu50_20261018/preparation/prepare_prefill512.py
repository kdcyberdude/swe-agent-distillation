"""Freeze a new original-placement512-token screen after closed causal controls."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
import inference_adk_31b_prefill512_screen as controller
from gpu_queue import validate


def prepare(admit):
    proof=HERE/'partition_quality_closed_audit_v1.json';assert proof.exists(),'Close both matched diagnostics before preparation/admission'
    spec=json.loads((HERE/'partition_quality_original_spec_v1.json').read_text());prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/prefill512_original_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==digest
        else:shutil.copyfile(source,target)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module','partition_witness_module'):
        source=Path(spec[key]);target=bundle/source.name
        if target.exists():assert sha(target)==sha(source)
        else:shutil.copyfile(source,target)
        spec[key]=str(target)
    scheduler=PERF/'inference_31b_prefill512.py';target=bundle/scheduler.name
    if target.exists():assert sha(target)==sha(scheduler)
    else:shutil.copyfile(scheduler,target)
    driver=PERF/'inference_adk_31b_prefill512_screen.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),prefill512_scheduler_module=str(target),prefill512_scheduler_module_sha256=sha(target),
        placement_diagnostic=str(proof),placement_diagnostic_sha256=sha(proof));spec['overrides']['port']=20363
    spec['contract']=('New original-placement native2K/512/2K near32K candidate. Keep all60 layers on their original GPUs10,10,10,10,10,10; '
        'the heterogeneous candidate retains its real failed seven-response quality prefix even if fresh standalone831 tests pass. '
        'Each phase one excluded warmup plus six original31489-token retrieval12-17 prompts, natural128cap/greedy42/top5,21responses. '
        'OriginalQAT/BF16activation+KV/TP1PP6/DP1/UUIDs/.8/maxseq6/2048enginecapacity/APCoff/32K/V2/seven slots unchanged. '
        'Only effective per-schedule native token budget changes2048/512/2048; original allocator/KV/result dependencies and kernels remain. '
        'Require actual512 useful batches, globalserial singleton/seven slots, all60 loaded layers, uncached/rawzero preemptions. '
        'Stop after first original public loss or exact same-engine token/text/finish/top5/5e-4 logprob failure; preserve healthy failed summary. '
        'Measure explicit phase wall and native prefill/decode histograms, six-GPU DRAM/PCIe/power/energy, and actual post-work board-tail samples. '
        'Conditional pipeline model suggests1.215x over2K, but omits launch/communication/kernel overhead; this is not a bound. '
        'Expected240-350seconds including cold compilation;900secondhardbound/22CPU195GiBhost/Docker16CPU64GiB/exclusiveGPUs0-5/GPU6excluded. '
        'Cheaper CPU work cannot establish GPU pipeline throughput or cross-chunk output quality. No full1501/1458no-loss/nativeSWE/600s milestone or automatic successor.')
    cache=controller.contract(spec);sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('prefill512_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image'];config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
    assert config['vllm_extra_args'][:-4]==spec['overrides']['vllm_extra_args']
    assert config['vllm_extra_args'][-4:]==['--scheduler-cls','inference_31b_prefill512.Prefill512Scheduler','--worker-extension-cls','inference_31b_partition_witness.PartitionWitness']
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION='+','.join(['10']*6) in command
    assert config['context_length']==32768 and config['pipeline_parallel']==6 and config['tensor_parallel']==1
    installed=HERE/'prefill512_installed_CPU_v1.json'
    if not installed.exists():
        code=('import inspect,json; from vllm.v1.core.sched.async_scheduler import AsyncScheduler; '
            'from inference_31b_prefill512 import Prefill512Scheduler; from vllm.distributed.utils import get_pp_indices; '
            'source=inspect.getsource(AsyncScheduler.schedule); assert "token_budget = self.max_num_scheduled_tokens" in source; '
            'rows=[get_pp_indices(60,i,6) for i in range(6)]; assert rows==[(0,10),(10,20),(20,30),(30,40),(40,50),(50,60)]; '
            'print(json.dumps(dict(passed=True,installed_native_budget_source=source,partitions=rows,observer_imported=True)))')
        result=subprocess.run(['docker','run','--rm','--network','none','--cpus','1','--memory','2g','-v',str(bundle)+':/observer:ro','-e','PYTHONPATH=/observer',
            '-e','VLLM_PP_LAYER_PARTITION='+','.join(['10']*6),'--entrypoint','python',spec['image'],'-c',code],check=True,capture_output=True,text=True,timeout=60)
        save(installed,json.loads(result.stdout.strip().splitlines()[-1]))
    cpu=HERE/'prefill512_CPU_v1.json';save(cpu,dict(passed=True,controller_tests=3,scheduler_test=1,actual_frozen_launch_checked=True,original_layer_assignment=True,
        model_startups=0,HTTP_requests=0,installed_CPU_sha256=sha(installed),source_sha256=sha(driver)))
    path=HERE/'prefill512_spec_v1.json';save(path,spec);sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'inference_31b_partition_witness.py',scheduler,
        PERF/'test_inference_31b_prefill512.py',PERF/'test_inference_adk_31b_prefill512_screen.py',ROOT/'benchmarks/gpu_setup/run.py',proof,path,cpu,installed,
        HERE/'prepare_partition.py',HERE/'original_placement_512_hypothesis_CPU_v1.json',Path(__file__).resolve()])
    job=dict(label='adk-31b-original-prefill512-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'prefill512_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,source_pins=len(sources),natural_responses=21,original_placement=True,full_quality_qualified=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
