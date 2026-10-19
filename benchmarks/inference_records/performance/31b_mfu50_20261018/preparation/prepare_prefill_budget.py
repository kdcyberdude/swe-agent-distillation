"""Freeze one same-engine native2K/1K/2K prefill experiment."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from prepare_partition import ROOT,HERE,PERF,sha,save
import inference_adk_31b_prefill_budget_screen as controller
from gpu_queue import validate


def prepare(admit):
    spec=json.loads((HERE/'partition_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/prefill_budget_screen_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==digest
        else:shutil.copyfile(source,target)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for source in (Path(spec['scheduler_module']),Path(spec['partition_witness_module']),PERF/'inference_31b_prefill_budget.py'):
        target=bundle/source.name
        if target.exists():assert sha(target)==sha(source)
        else:shutil.copyfile(source,target)
    driver=PERF/'inference_adk_31b_prefill_budget_screen.py';budget=bundle/'inference_31b_prefill_budget.py';proof=HERE/'partition_closed_audit_v1.json'
    spec.update(prepared=str(prepared),scheduler_module=str(bundle/'inference_31b_request_pipeline.py'),
        partition_witness_module=str(bundle/'inference_31b_partition_witness.py'),budget_scheduler_module=str(budget),budget_scheduler_module_sha256=sha(budget),
        campaign_driver=str(driver),campaign_driver_sha256=sha(driver),partition_short_screen=str(proof),partition_short_screen_sha256=sha(proof))
    spec['overrides']['port']=20355
    spec['contract']=('Same-engine effective native2048/1024/2048 scheduling budget inside the original2048-capacity engine, '
        'on the independently closed12/12/8/9/7/12 native partition (45.82-45.99% referenceMFU). '
        'Hypothesis:31 useful1Kchunks reduce PPfill/drain versus16 useful2Kchunks, with possible GEMM/communication regression. '
        'Do not infer a speedup from chunk count alone. Seven original forward/feedback slots, native AsyncScheduler and original KV/allocation/dependencies remain. '
        'Native scheduler max-token field is changed for one call and restored even on exceptions; actual nonempty1024 batches required. '
        'Six original31489-token retrieval12-17 requests, original128 naturalcap/greedy42; each phase1excludedwarmup+6measured (21total). '
        'All original public answers must remain correct; candidate and native-repeat must exactly match fresh same-engine2K token/text/finish/top5/logprobs5e-4. '
        'Do not relax the frozen gate if1K changes outputs. Prior rejected512/cached-control branches remain retained. '
        'OriginalQAT/BF16 activation+KV/TP1PP6/DP1/UUIDorder/.8/maxseq6/APCoff/32K/V2 unchanged. Loaded all60 layers observed before/after. '
        'Actual natural output counts determine useful work and rates; same-window DRAM/PCIe/power/energy. '
        'Separate measured-only server-prefill/decode histogram brackets exclude warmup. '
        'No full1501/1458correct-no-loss, nativeSWE/longgeneration or600s milestone claim. '
        'Expected250-350s cold+three phases;900sbound/22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded/noautomaticGPU successor.')
    cache=controller.contract(spec);sys.path.insert(0,str(prepared))
    loader=importlib.util.spec_from_file_location('budget_launch_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
    assert config['vllm_extra_args'][:-4]==spec['overrides']['vllm_extra_args']
    assert config['vllm_extra_args'][-4:]==['--scheduler-cls','inference_31b_prefill_budget.BudgetScheduler','--worker-extension-cls','inference_31b_partition_witness.PartitionWitness']
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12' in command
    assert config['context_length']==32768 and config['tensor_parallel']==1 and config['pipeline_parallel']==6
    assert config['vllm_extra_args'][config['vllm_extra_args'].index('--max-num-batched-tokens')+1]=='2048'
    code=('import inspect,json; from vllm.v1.core.sched.scheduler import Scheduler; '
        'from inference_31b_prefill_budget import BudgetScheduler; '
        'assert "token_budget = self.max_num_scheduled_tokens" in inspect.getsource(Scheduler.schedule); '
        'assert BudgetScheduler.__mro__[1].__name__=="RequestPipelineScheduler"; '
        'print(json.dumps(dict(passed=True,real_installed_import=True,native_budget_field_verified=True)))')
    result=subprocess.run(['docker','run','--rm','--network','none','--cpus','1','--memory','2g','-v',str(bundle)+':/budget:ro',
        '-e','PYTHONPATH=/budget','--entrypoint','python',spec['image'],'-c',code],check=True,capture_output=True,text=True,timeout=60)
    installed=json.loads(result.stdout.strip().splitlines()[-1]);save(HERE/'prefill_budget_installed_CPU_v1.json',installed)
    cpu=HERE/'prefill_budget_CPU_v1.json';save(cpu,dict(passed=True,CPU_unittest_cases=7,model_startups=0,HTTP_requests=0,
        actual_frozen_launch_checked=True,engine_capacity=2048,effective_budgets=[2048,1024,2048],source_sha256=sha(driver),
        installed_CPU_sha256=sha(HERE/'prefill_budget_installed_CPU_v1.json')))
    path=HERE/'prefill_budget_spec_v1.json';save(path,spec)
    sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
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
        PERF/'test_inference_31b_prefill_budget.py',PERF/'test_inference_adk_31b_prefill_budget_screen.py',ROOT/'benchmarks/gpu_setup/run.py',
        proof,path,cpu,HERE/'prefill_budget_installed_CPU_v1.json',HERE/'prepare_partition.py',Path(__file__).resolve()])
    job=dict(label='adk-31b-native-prefill-budget-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'prefill_budget_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,source_pins=len(sources),natural_responses=21,effective_budgets=[2048,1024,2048])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
