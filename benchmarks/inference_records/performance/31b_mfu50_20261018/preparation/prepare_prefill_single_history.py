"""Admit one unchanged-kernel prefill-single/decode-batched numerical screen."""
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
import inference_adk_31b_prefill_single_history as controller


def prepare(admit):
    proof=HERE/'cast_mixed_final_prefill_geometry_v1.json';diagnosis=json.loads(proof.read_text())
    assert len(diagnosis['paired_final_prefill_scheduler_geometry'])==6 and not diagnosis['arithmetic_root_cause_proven']
    operation_proofs=[HERE/f'projection_batch_gpu{gpu}_closed_audit_v1.json' for gpu in (2,5)]
    for path in operation_proofs:
        evidence=json.loads(path.read_text());assert evidence['completed']
        assert not any(r['batch'] in (2,6) for r in evidence['geometry_changes'])
    spec=json.loads((HERE/'cast_mixed_history_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/prefill_single_history_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for source in Path(spec['scheduler_module']).parent.glob('*.py'):copy(source,bundle/source.name)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module','isolated_budget_module'):
        spec[key]=str(bundle/Path(spec[key]).name)
    module=PERF/'inference_31b_prefill_single.py';copy(module,bundle/module.name)
    driver=PERF/'inference_adk_31b_prefill_single_history.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        prefill_single_module=str(bundle/module.name),prefill_single_module_sha256=sha(module))
    spec['overrides']['port']=20741
    with socket.socket() as probe:probe.bind(('127.0.0.1',20741))
    scope=(
        'Final acceptance remains original31BQAT/BF16 native agent/SWE including long replies and useful near32K work, '
        '>50% usefulBF16/FP32-reference MFU600s/all10minutes, fullquality/equivalent-quality coldtime/energy. '
        'Prior native mixed6 passed30 public repeats but failed allsix frozen long-history probability gates at position0, '
        'despite identical greedy replies. The retained API/scheduler-ID join proves changed own-prefill chunks '
        'or total final-prefill batch size for allsix histories; not a causal kernel proof. '
        'Six retained native projection inputs on both4090GPU2/5090GPU5 match at M1/M2/M6; largeM changes exist. '
        'Those cheap operation/control data cannot establish fullmodel or native sampling quality. '
        'Test one source-pinned selective-admission hypothesis before changing kernels/precision or running actors. '
        'One sameengine serialbefore/candidate6/serialafter,18responses,max36864gentokens, original six SWE '
        'firstturns4101..26698prompttokens, natural2048/greedy42/top5/5e-4/token/text/finish/cache0/preempt0 gates. '
        'No min_tokens/ignoreEOS/padding/answer inputs/referencecontinuations/retries/reselection; original actor '
        'temp.2/top_p.95/16Koutputcap/tools/closedloophistories unchanged in finalacceptance and not exercised here. '
        'Only candidate admission changes: when runningprefill or waitingprefill canbe admitted, use the previously '
        'source-reviewed native one-request loop guard/rotation; when only decode canbe admitted, unchanged nativeAsync '
        'may batch real requests. Preserve original perrequest1K prefill chunks, original2048capacity/maxseq6/APCoff/32K/'
        'TP1PP6DP1/V2/seven slots/partition12,12,8,9,7,12/.8VRAM/castpreservation1/otherinvarianceflags0. '
        'No sampled-token feedback/attention/Marlin/vocabularyhead/devicebody or precision changes; noMTP in this candidate. '
        'Global request-isolation selector remainsfalse; each actual selective-prefill guard decision logged separately '
        'with selected request tokenstate before scheduling. Reject any candidate mixed-prefill output beforeworkerdispatch. '
        'Require actual multi-request decode-only batches, one decodeinput perrequest, and exact full-prefill chunk '
        'signatures matching both serialcontrols by actualAPIID/schedulerID join. No singletonfallback gain credit. '
        'Fourteen newCPU cases cover prefill->decode transition, eligiblewaiting/skippedqueue, fullcapacitydecode, '
        'failurecapacity restoration, invalidmode, mixedprefill/falsemetadata/no-batch rejection, contiguousprompt '
        'signatures and privatebinding restoration. Actual nativeRequest tokenfields/guardtransition and installed '
        'scheduler source hash/import checked withoutGPU; actual frozenCLI/UUID/policy/privatebundle checked. '
        'Reuse original tested concurrentHTTPscreen/frozencomparison/observercleanup/coldsampler/readout. '
        'First failing phase stops successors; already dispatched six responses finish and are retained. '
        'All postready prefill/decode counters, DRAM/PCIe, boardenergy and separate wholecoldmodel energy retained. '
        'Expected350-550s,980s postreadyadmission/1100scollectors/1300s wholejobhardbound,22CPU195GiBhost/'
        'Docker16CPU64GiB; exclusivecanonicalGPUs0-5/GPU6excluded. FIFO preserves livequality and priorityowners. '
        'No automatic successor or default/hardware/image change; a passing short gate does not establish fullquality/nativeactors/sustainedMFU.')
    spec['contract']=scope;cache=controller.mixed.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('prefill_single_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    assert config['vllm_extra_args']==spec['overrides']['vllm_extra_args']+[
        '--scheduler-cls',controller.SCHEDULER,'--worker-extension-cls',controller.mixed.base.policy.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and str(bundle)+':/request_pipeline:ro' in command
    for key,value in controller.mixed.base.policy.POLICY.items():assert command.count(key+'='+value)==1
    code='''import inspect,json
from types import SimpleNamespace
from inference_31b_prefill_single import PrefillSingleScheduler,needs_single_request
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request
from vllm import SamplingParams
assert 'self.requests' in inspect.getsource(Scheduler.__init__) and 'self.skipped_waiting' in inspect.getsource(Scheduler.__init__)
request=Request('CPU_only',[1,2],SamplingParams(max_tokens=8),None)
assert request.num_prompt_tokens==2 and request.num_computed_tokens==0
s=SimpleNamespace(running=[request],waiting=[],skipped_waiting=[],max_num_running_reqs=6)
assert needs_single_request(s)
request.num_computed_tokens=2
assert not needs_single_request(s)
print(json.dumps(dict(installed_native_request_guard_passed=True,native_source_hash_checked=True,CPU_only=True,GPU_devices=0,model_startups=0)))
'''
    imported_path=HERE/'prefill_single_history_installed_CPU_v1.json'
    if not imported_path.exists():
        cmd=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=128m',
            '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONPATH=/code','-e','XDG_CACHE_HOME=/tmp/cache',
            '--mount','type=bind,src='+str(bundle)+',dst=/code,readonly','--entrypoint','/usr/bin/python3',spec['image_id'],'-B','-c',code]
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
        save(imported_path,dict(returncode=result.returncode,command=cmd,stdout=result.stdout,stderr=result.stderr,
            module_sha256=sha(module)))
    installed=json.loads(imported_path.read_text());assert installed['returncode']==0 and installed['module_sha256']==sha(module)
    cpu=HERE/'prefill_single_history_CPU_v1.json';save(cpu,dict(passed=True,new_CPU_regressions=14,
        actual_installed_native_request_guard_passed=True,actual_frozen_launch_checked=True,command=command,model_startups=0,GPU_devices=0))
    path=HERE/'prefill_single_history_spec_v1.json';save(path,spec);sources=set()
    pending=[driver,module,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in modules:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update((path,cpu,proof,*operation_proofs,imported_path,Path(__file__).resolve(),PERF/'gpu_queue.py',
        PERF/'test_inference_31b_prefill_single.py',PERF/'test_inference_adk_31b_prefill_single_history.py',ROOT/'benchmarks/gpu_setup/run.py'))
    job=dict(label='adk-31b-prefill-single-decode-batch-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,
        max_ram_gib=195,timeout_seconds=1300,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=scope)
    validate(job);manifest=HERE/'prefill_single_history_job_v1.json';save(manifest,job)
    save(HERE/'prefill_single_history_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=1300,
        numerical_gate_pending=True,job_sha256=sha(manifest),decision=scope))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc',str(state['daemon_pid']),'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free>50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available>30*2**30
        for label in state['running']:
            launch=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text());assert Path('/proc',str(launch['pid'])).exists()
        save(HERE/'prefill_single_history_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
