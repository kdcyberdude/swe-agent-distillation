"""Prepare one larger-prefill screen with unchanged work and frozen quality gates."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[5];PERF=ROOT/'benchmarks/training_perf';HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(PERF))
import inference_adk_31b_prefill8k_screen as controller
from gpu_queue import validate


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path,value):
    text=json.dumps(value,indent=2)+'\n'
    if path.exists():
        if path.read_text()!=text:raise ValueError('Preserve differing retained preparation')
    else:path.write_text(text)


def prepare(admit):
    spec=json.loads((HERE/'request_pipeline_spec_v2.json').read_text())
    natural=HERE/'request_pipeline_natural_canary_closed_audit_v1.json';proof=json.loads(natural.read_text())
    assert proof['canary_passed'] and proof['newly_correct_GSM340_both_repeats_pass']
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/prefill8k_screen_v1');prepared.mkdir(parents=True,exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==digest
        else:shutil.copyfile(source,target)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for name in ['inference_31b_request_pipeline.py','inference_31b_prefill8k.py']:
        source=PERF/name;target=bundle/name
        if target.exists():assert sha(target)==sha(source)
        else:shutil.copyfile(source,target)
    spec.update(prepared=str(prepared),scheduler_module=str(bundle/'inference_31b_request_pipeline.py'),
        scheduler_module_sha256=sha(bundle/'inference_31b_request_pipeline.py'),
        prefill_scheduler_module=str(bundle/'inference_31b_prefill8k.py'),prefill_scheduler_module_sha256=sha(bundle/'inference_31b_prefill8k.py'),
        campaign_driver=str(PERF/'inference_adk_31b_prefill8k_screen.py'),campaign_driver_sha256=sha(PERF/'inference_adk_31b_prefill8k_screen.py'),
        actual_engine_capacity=8192,control_scheduled_token_budget=2048,candidate_scheduled_token_budget=8192,
        preceding_natural_canary=str(natural),preceding_natural_canary_sha256=sha(natural))
    spec['overrides']['port']=20350
    spec['contract']=('One bounded next test after exact54-response1.647x screen and independently passed26 natural responses. '
        'Prefill accounts for97% usefulFLOPs; current shortMFU25.06% is below50. '
        'Actual model-runner capacity8192 in both controls/candidate; native serial controls schedule2048 tokens '
        'and the isolated6 candidate schedules8192, proven in native per-step witnesses. '
        'Reference overrides remain2048 as the explicit qualified basis; the controller adds only the declared '
        '8192-capacity/scheduler override before startup and records the actual normalized configuration. '
        'Original QAT/BF16/32K/TP1PP6/DP1/canonical0-5/seed42/.8/APCoff/maxseq6/V2/sevenQueueSlots remain. '
        'Same18 real growing histories/fixed128greedy42/top5/5e-4/cache0/rawpreempt0 in same-engine native2K/'
        'isolated6-8K/native2K,54responses+3warmups. All frozen token/text/finish/top5/logprob and repeat '
        'gates must pass before any short gain is qualified. Actual useful8192 tokens must occur; no padding credit. '
        'Native kernels/weights/precision/reductions unchanged, no speculative decoding. '
        'Larger capacity/compilation/KV reservations are part of this unqualified cohort, not the old600s policy. '
        'Check cache pressure and stop on rawpreemption or invalid work. All0-5 exclusive/GPU6excluded; '
        '22CPU195GiB/Docker16CPU64GiB/900s including coldstartup. Preserve prior runs and live workers. '
        'No full1501, real600s or50% promotion and no automaticGPU successor.')
    path=HERE/'request_pipeline_spec_v3.json';save(path,spec)
    controller.pipeline.contract(spec)
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('prefill8k_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);seen={}
    class Boundary(Exception):pass
    def boundary(args,settings,configure):
        configure(benchmark);benchmark.IMAGE=settings['image']
        config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|settings['overrides'],prepared)
        directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True)
        command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE');flags=config['vllm_extra_args']
        assert flags[flags.index('--max-num-batched-tokens')+1]=='8192'
        assert flags[-1]=='inference_31b_prefill8k.Prefill8kScheduler'
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
        assert config['context_length']==32768 and config['gpu_memory_utilization']==.8 and config['pipeline_parallel']==6
        seen.update(actual_frozen_normalizer_Docker=True,actual_capacity=8192,qualified_basis_budget=2048)
        raise Boundary
    original=controller.pipeline.native.run;controller.pipeline.native.run=boundary
    try:
        try:controller.run(SimpleNamespace(output=prepared/'CPU_NOT_CREATED'),spec)
        except Boundary:pass
        else:raise ValueError('CPU launch boundary not reached')
    finally:controller.pipeline.native.run=original
    program=('import json;import inference_31b_prefill8k as p;'
        'assert p.budget(False)==2048 and p.budget(True)==8192;'
        'print(json.dumps(dict(native_function_compiled=callable(p.ISOLATED_SCHEDULE),control_budget=p.budget(False),candidate_budget=p.budget(True))))')
    result=subprocess.run(['docker','run','--rm','--network','none','--cpus','2','--memory','4g',
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONPATH=/request_pipeline',
        '-v',str(bundle)+':/request_pipeline:ro','--entrypoint','/usr/bin/python3',spec['image_id'],'-c',program],capture_output=True,text=True,timeout=60)
    save(HERE/'prefill8k_installed_CPU_v1.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));assert result.returncode==0
    cpu=HERE/'prefill8k_CPU_v1.json';save(cpu,dict(passed=True,CPU_regressions=3,model_startups=0,HTTP_requests=0,spec_sha256=sha(path),**seen))
    pending=[PERF/'inference_adk_31b_prefill8k_screen.py',PERF/'inference_adk_admitted_campaign.py'];sources=set()
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'inference_31b_prefill8k.py',
        PERF/'test_inference_adk_31b_prefill8k_screen.py',ROOT/'benchmarks/gpu_setup/run.py',path,cpu,natural,Path(__file__).resolve()])
    job=dict(label='adk-31b-request-isolated-pipeline-screen-20261018-v3',kind='performance',gpus=list(range(6)),
        cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'prefill8k_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,source_pins=len(sources),actual_capacity=8192,control_budget=2048,candidate_budget=8192)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
