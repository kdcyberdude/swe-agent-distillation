"""Bounded decode cohort alignment after the no-batching negative control."""
import argparse
import ast
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_prefill_coalesced_history as controller


def prepare(admit):
    proof=HERE/'prefill_single_history_closed_audit_v1.json';old=json.loads(proof.read_text())
    assert old['observed_responses']==18 and all(old['independent_checks'][p+'_frozen'] for p in ('serial_before','mixed6','serial_after'))
    assert old['selective_prefill_admission']['actual_decode_batch_count']==0 and not old['frozen_mixed_history_qualified']
    raw=Path('/tmp/native-empty-dispatch-CPU-v1.log').read_text();native=json.loads(raw.strip().splitlines()[-1])
    assert native['CPU_only'] and [r['older_results_consumed'] for r in native['actual_native_empty_dispatch_cases']]==[0,1]
    save(HERE/'prefill_coalescing_native_empty_CPU_v1.json',native|dict(checker_sha256=sha(HERE/'check_native_empty_dispatch_CPU.py')))
    spec=json.loads((HERE/'prefill_single_history_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/prefill_coalesced_history_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for source in Path(spec['scheduler_module']).parent.glob('*.py'):copy(source,bundle/source.name)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module','isolated_budget_module','prefill_single_module'):
        spec[key]=str(bundle/Path(spec[key]).name)
    module=PERF/'inference_31b_prefill_coalesced.py';copy(module,bundle/module.name)
    driver=PERF/'inference_adk_31b_prefill_coalesced_history.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        coalesced_module=str(bundle/module.name),coalesced_module_sha256=sha(module));spec['overrides']['port']=20743
    with socket.socket() as probe:probe.bind(('127.0.0.1',20743))
    scope=(
        'Final acceptance remains native31BQAT/BF16 agent/SWE including long replies/useful near32K, >50%usefulMFU '
        '600s/all10minutes and noqualityloss, wholejobtime/energy and prefill/generation/power/DRAM/PCIe. '
        'Prior selectiveprefill run completed18 frozen replies and exact nativechunk signatures, but everybatch '
        'was singleton. It failed its mandatory real-batch gate, not frozen numerics. Source enforces next_decode_eligible_step '
        'to preserve PP6 sampled-token slotring cadence; eager eligibility can keep requests staggered. '
        'Test one bounded alignment policy: only when exactlyone decode request is eligible nextstep and another '
        'can become eligible later, defer atmost5steps by calling unchanged nativeScheduler with zerotokenbudget. '
        'Do not mutate request eligibility/cadence, remove empty dispatches, drop feedback or add padding. '
        'Actual nativeEngineCore CPU methods verify emptyoutputs are still dispatched and consume olderresults '
        'when its queue fills. CPUfakes cannot prove GPUfeedback correctness; require original frozen long-history gate. '
        'All existing source-reviewed singleton1K prefill admission and original nativeAsync decoding retained. '
        'One sameengine serial/candidate6/serial with original six realSWE firstturns/natural2048/greedy42/top5/'
        'token/text/finish/5e-4/cache0/preempt0,18responses/max36864gentokens. No forcedlength/answerinput/'
        'referencecontinuation/retry/reselection. Same QAT/BF16activation+KV/TP1PP6DP1/maxseq6/.8VRAM/32K/APCoff/'
        '2048capacity/1Kcap/V2/seven slots/partition12,12,8,9,7,12/castpolicy. NoMTP or kernel/precision change. '
        'Require actual decode-only multirequest batches, all6 identical fullprefill chunk signatures and all18 '
        'original frozen replies. Each coalescing tick logs ready/later IDs and native eligibility before/after, '
        'must be empty with unchanged cadence and bounded5consecutive ticks. Every native scheduled step still '
        'runs through the original EngineCore execute_model path, including zero-work steps. '
        'Nine new scheduler/controller CPU cases pass; two actual installedEngineCore emptydispatch CPU cases '
        'pass; unchanged14prefill/controller and5independent cumulative-audit cases retained. InitialCPUfixture '
        'omitted nativecounter advance on single-prefill calls; failure/source retained and fixture corrected, '
        'production code unchanged. Actual installedRequest eligibility and custommodule import checked. '
        'Stop before successorphase at first unchanged frozen failure; already dispatched replies finish. '
        'Retain phase/wholecold power, hardwarecounters and actual protocol/source evidence. '
        'Expected350-550s;980spostready/1100scollectors/1300squeuehardbound,22CPU195GiBhost/Docker16CPU64GiB, '
        'canonical0-5exclusive/GPU6excluded. FIFO respects liveowners. No default/hardware change, automatic successor '
        'or fullcorpus/nativeactor/taskquality/sustained claim from this screen.')
    spec['contract']=scope;cache=controller.original.mixed.base.policy.base.contract(spec);sys.path.insert(0,str(prepared))
    loader=importlib.util.spec_from_file_location('coalescing_launch_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    assert config['vllm_extra_args']==spec['overrides']['vllm_extra_args']+[
        '--scheduler-cls',controller.SCHEDULER,'--worker-extension-cls',controller.original.mixed.base.policy.EXTENSION]
    assert '--speculative-config' not in config['vllm_extra_args'] and 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    for key,value in controller.original.mixed.base.policy.POLICY.items():assert command.count(key+'='+value)==1
    installed_path=HERE/'prefill_coalescing_installed_CPU_v1.json'
    if not installed_path.exists():
        code='''import json
from vllm import SamplingParams
from vllm.v1.request import Request
from inference_31b_prefill_coalesced import PrefillCoalescedScheduler,readiness
a,b=[Request(k,[1,2],SamplingParams(max_tokens=8),None) for k in ('a','b')]
for request in (a,b):
 request.num_computed_tokens=2;request.append_output_token_ids([3])
a.next_decode_eligible_step=1;b.next_decode_eligible_step=2
assert readiness([a,b],1)==(['a'],['b']) and readiness([a,b],2)==(['a','b'],[])
assert a.next_decode_eligible_step==1 and b.next_decode_eligible_step==2
print(json.dumps(dict(actual_native_Request_eligibility_passed=True,CPU_only=True,GPU_devices=0,model_startups=0)))
'''
        cmd=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=128m',
            '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONPATH=/code','-e','XDG_CACHE_HOME=/tmp/cache',
            '--mount','type=bind,src='+str(bundle)+',dst=/code,readonly','--entrypoint','/usr/bin/python3',spec['image_id'],'-B','-c',code]
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
        save(installed_path,dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,command=cmd,module_sha256=sha(module)))
    imported=json.loads(installed_path.read_text());assert imported['returncode']==0 and imported['module_sha256']==sha(module)
    cpu=HERE/'prefill_coalescing_CPU_v1.json';save(cpu,dict(passed=True,new_regressions=9,actual_native_empty_cases=2,
        actual_frozen_launch_checked=True,command=command,GPU_devices=0,model_startups=0))
    path=HERE/'prefill_coalesced_history_spec_v1.json';save(path,spec);sources=set();pending=[driver,module,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in modules:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update((path,cpu,proof,installed_path,HERE/'prefill_coalescing_native_empty_CPU_v1.json',HERE/'check_native_empty_dispatch_CPU.py',
        Path(__file__).resolve(),PERF/'gpu_queue.py',PERF/'test_inference_31b_prefill_coalesced.py',
        PERF/'test_inference_adk_31b_prefill_coalesced_history.py',ROOT/'benchmarks/gpu_setup/run.py'))
    job=dict(label='adk-31b-prefill-coalesced-history-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,
        max_ram_gib=195,timeout_seconds=1300,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=scope)
    validate(job);manifest=HERE/'prefill_coalesced_history_job_v1.json';save(manifest,job)
    save(HERE/'prefill_coalesced_history_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=1300,
        real_batching_and_numerics_pending=True,job_sha256=sha(manifest),decision=scope))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc',str(state['daemon_pid']),'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free>50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024;assert available>30*2**30
        for label in state['running']:
            launch=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text());assert Path('/proc',str(launch['pid'])).exists()
        save(HERE/'prefill_coalesced_history_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
