"""CPU-check and optionally admit one cast-preserving native B6 canary."""
import argparse
import ast
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys

from prepare_partition import ROOT, HERE, PERF, sha, save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_cast_batch_canary as controller


def prepare(admit):
    spec=json.loads((HERE/'cast_budget_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_batch_canary_v1'); prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name; assert sha(source)==digest; copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module'):
        source=Path(spec[key]); target=bundle/source.name; copy(source,target); spec[key]=str(target)
    for name in ('inference_31b_policy_witness.py','inference_adk_qat_attention_probe.py'):copy(PERF/name,bundle/name)
    driver=PERF/'inference_adk_31b_cast_batch_canary.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port']=20454
    with socket.socket() as probe:probe.bind(('127.0.0.1',20454))
    cache=controller.policy.base.contract(spec)
    reference={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['b1_reference']['outputs']).read_text().splitlines())}
    reference_tokens=sum(len(reference[kind,i]['token_ids']) for kind,indices in controller.GROUPS for i in indices)*2
    spec['contract']=(
        'Native agent/SWE including long replies remains final acceptance. One changed-compiler-policy quality screen: '
        'native mixed-requestB6/three sensitive cases/B6, all groups twice, original30 natural responses. '
        'Preserve math828..833 and HumanEval126..131 original companions, plusGSM85/408/340. '
        'Original prompts/greedy42/natural512math/1024code caps/host-only public graders/1458-correct nativeB1 reference. '
        'Stop after first dispatched group with original-correct loss or unstable token/text/finish repeat. '
        'No resampling, preferred-response selection, forcedoutput, reference continuation, answer or verifier injection. '
        'Same official31BQAT/BF16activation+KV/TP1PP6DP1/canonical0-5/partition12,12,8,9,7,12/.8/maxseq6/'
        '2048capacity/effective1K/nativeAsyncScheduler/APCoff/V2/seven slots/cast-preservation1/otherinvarianceflags0. '
        'Unlike the passing isolated-model-batch diagnostic, native scheduler may put multiple real requests in each '
        'model batch. Actual mixed batches, budget/placement/policy/owners and zero cache/preemption are witnessed. '
        'No new attention/projection/reduction/quantization kernel or model change. Cast preservation is the already '
        'screened compiler policy; olddefault B6 failures remain failed for that policy. '
        'Six CPU cases cover success, first public loss, unstable repeat, cached replies, lack of actual mixed batching '
        'and preemption, through original observer finally and allthree cleanup calls. '
        'A passed canary only permits later unchanged frozen long-history numerical testing and profiling. '
        'It does not qualify original1501/no-loss or native task quality, nor any MFU/speed improvement. '
        'The existing serial full-quality sweep and queued native six-agent diagnostic remain unchanged. '
        f'Fixed reference output count{reference_tokens}; worst original caps21504generatedtokens. '
        'Expected180-420s including coldstartup, max900s queuehardbound;22CPU195GiBhost/Docker16CPU64GiB, '
        'GPUs0-5 exclusive/GPU6excluded. Native660s postready collectors retained; no extrapolated counters or '
        'whole-job performance qualification. FIFO after live/queued priority work; no automatic successor. '
        'Reason: native serial B1 leaves decode weight reuse low; request-isolated overlap gave only1.34134x/9.65% '
        'on natural long-reply replay. Batch6 can reuse weights, but its changed geometry needs independent quality '
        'evidence under the cast-preserving policy before any costly full corpus or performance promotion.')
    sys.path.insert(0,str(prepared)); loader=importlib.util.spec_from_file_location('cast_B6_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.policy.base.configure(benchmark,spec,cache,policy=controller.policy.POLICY,extension=controller.policy.EXTENSION)
    benchmark.IMAGE=spec['image'];config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    assert config['vllm_extra_args']==spec['overrides']['vllm_extra_args']+[
        '--scheduler-cls','inference_31b_prefill_budget.BudgetScheduler','--worker-extension-cls',controller.policy.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert 'VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12' in command and str(bundle)+':/request_pipeline:ro' in command
    for key,value in controller.policy.POLICY.items():assert command.count(key+'='+value)==1
    assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()==spec['image_id']
    cpu=HERE/'cast_batch_canary_CPU_v1.json';save(cpu,dict(passed=True,CPU_regressions=6,actual_frozen_launch_checked=True,
        reference_output_tokens=reference_tokens,maximum_output_tokens=21504,command=command,GPU_devices=0,model_startups=0,
        source_sha256={str(p):sha(p) for p in (driver,PERF/'test_inference_adk_31b_cast_batch_canary.py')}))
    path=HERE/'cast_batch_canary_spec_v1.json';save(path,spec)
    sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dep=PERF/(module.split('.')[0]+'.py')
                if dep.exists():pending.append(dep)
    sources.update((path,cpu,Path(__file__).resolve(),PERF/'test_inference_adk_31b_cast_batch_canary.py',
        PERF/'gpu_queue.py',ROOT/'benchmarks/gpu_setup/run.py',HERE/'native_SWE_long_reply_acceptance_v1.json'))
    job=dict(label='adk-31b-cast-native-B6-canary-20261018-v1',kind='performance',gpus=list(range(6)),
        cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'cast_batch_canary_job_v1.json';save(manifest,job)
    save(HERE/'cast_batch_canary_admission_decision_v1.json',dict(CPU_passed=True,quality_only=True,
        prospective_changed_policy='Native mixed-request batches with previously screened precision-cast preservation',
        hard_bound_seconds=900,reference_output_tokens=reference_tokens,job_sha256=sha(manifest),decision=spec['contract']))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path(f'/proc/{state["daemon_pid"]}/cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending']
        assert shutil.disk_usage(prepared).free>50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available>30*2**30
        save(HERE/'cast_batch_canary_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'],reference_output_tokens=reference_tokens)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
