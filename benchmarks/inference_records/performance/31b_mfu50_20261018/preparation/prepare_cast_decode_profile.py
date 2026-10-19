"""Freeze one current-policy decode profile after CPU controller checks."""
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
import inference_adk_31b_cast_decode_profile as controller


def prepare(admit):
    spec=json.loads((HERE/'natural_pipeline_spec_v1.json').read_text())
    proof=HERE/'natural_pipeline_completed_response_recovery_v1.json'
    assert json.loads(proof.read_text())['independent_frozen_natural_history_evidence_passed']
    launcher=HERE/'decode_trace_launcher_CPU_v1.json';assert json.loads(launcher.read_text())['returncode']==0
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_decode_profile_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module','isolated_budget_module'):
        source=Path(spec[key]);target=bundle/source.name;copy(source,target);spec[key]=str(target)
    for name in ('inference_31b_policy_witness.py','inference_adk_qat_attention_probe.py'):copy(PERF/name,bundle/name)
    driver=PERF/'inference_adk_31b_cast_decode_profile.py';nsys=Path('/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2')
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        natural_response_evidence=str(proof),natural_response_evidence_sha256=sha(proof),
        nsys_root=str(nsys),nsys_launcher_sha256=sha(nsys/'bin/nsys'))
    spec['overrides']['port']=20460
    with socket.socket() as probe:probe.bind(('127.0.0.1',20460))
    spec['contract']=(
        'Final acceptance: native agent/SWE including long replies, usefulMFU>50% over600s/all10minutes with noqualityloss. '
        'Current120s native tool-loop observation11.36..18.98%MFU bounds does not characterize warmednear32K. '
        'Native mixed-history trial stopped at its original5e-4/top5 gate: all six greedy responses identical, '
        'but altered probabilities even at first generated token. It remains failed; no tolerance relaxation or promotion. '
        'This profile uses the passing SINGLETON-model-batch cast policy, not the failed mixed-request candidate. '
        'The older trace used equal10-layer/defaultcompiler policy; it does not identify current native costs. '
        'Before implementing a kernel/scheduler change, need actual compute/launch/NCCL/wait attribution on current '
        'heterogeneous placement and natural long outputs. Cheaper CPU counters and old-policy traces cannot provide it. '
        'Original six retained SWE first-turn histories4101..26698 prompttokens, natural2048 outputcap/greedy42/top5, '
        'serial/concurrent6-isolated-singleton/serial,18responses,max36864generatedtokens. '
        'Reuse unchanged original frozen token/text/finish/top5/logprob5e-4/cache0/preempt0 gates and phase controller. '
        'Stop at first failed gate; finish alreadydispatched natural replies, preserve all partial data, no retries. '
        'OriginalQAT/BF16activation+KV/TP1PP6DP1/canonical0-5/partition12,12,8,9,7,12/.8/maxseq6/32K/'
        '2Kcapacity/effective1K/APCoff/V2/seven slots/cast-preservation1/otherinvarianceflags0 unchanged. '
        'One private CUDA/Nsight range before any candidate HTTP payload; delay256 native worker iterations '
        'then at most32, cuda/nvtx/nccl/osrt/nodegraphs, CPU sampling/contextswitch off, no kill. '
        'Actual annotations must establish which requests/iterations are decode and cover all six ranks. '
        'Exactly one controlled start/stop and complete SQLite export required. No profiler restart or TorchKineto. '
        'Profiled timing and instrumentation overhead remain diagnostic, not new MFU/speedup qualification. '
        'Five CPU cases pass for first-payload arming, concurrency, one stop and sourcebinding restoration on success/error; '
        'the imported natural controller already has five actual observer-cleanup regressions. '
        'Policy/placement/owners before/after, every scheduler step, postready1100s counters/power and separate '
        'wholecoldmodel energy retained. Traces/caches external. Expected450-650s including coldstart/export; '
        '980s phaseadmission deadline/1300s hardqueuebound,22CPU195GiBhost/Docker16CPU64GiB,exclusive0-5/GPU6excluded. '
        'FIFO preserves live quality/MTP/unrelated owners. No image/hardware/settings/defaultservice change, '
        'full1501/taskquality/sustained50 claim or automatic successor.')
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('cast_decode_profile_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,controller.base.policy.base.contract(spec));benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True)
    # The normalizer and Docker builder are the actual frozen serving sources.
    # Their output is inspected only; no Docker/GPU model process is launched.
    trace=private/'cuda_trace'
    if trace.exists():assert not list(trace.iterdir());trace.rmdir()
    command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE');args=config['vllm_extra_args']
    assert args==spec['overrides']['vllm_extra_args']+['--scheduler-cls','inference_31b_isolated_budget.IsolatedBudgetScheduler',
        '--worker-extension-cls',controller.base.policy.EXTENSION,'--profiler-config',json.dumps(controller.PROFILER)]
    assert command[-3:]==['python3','/reproduction/runtime.py','serve'] and command[command.index('--entrypoint')+1]=='/nsys/bin/nsys'
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert command.count('--capture-range-end=repeat:1:async')==1 and str(bundle)+':/request_pipeline:ro' in command
    for key,value in controller.base.policy.POLICY.items():assert command.count(key+'='+value)==1
    assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()==spec['image_id']
    cpu=HERE/'cast_decode_profile_CPU_v1.json';save(cpu,dict(passed=True,controller_CPU_cases=5,
        unchanged_native_cleanup_cases_previously_passed=5,actual_frozen_launch_checked=True,command=command,
        model_startups=0,GPU_devices=0,source_sha256={str(p):sha(p) for p in (driver,PERF/'test_inference_adk_31b_cast_decode_profile.py')}))
    path=HERE/'cast_decode_profile_spec_v1.json';save(path,spec);sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dep=PERF/(module.split('.')[0]+'.py')
                if dep.exists():pending.append(dep)
    sources.update((path,cpu,proof,launcher,Path(__file__).resolve(),PERF/'test_inference_adk_31b_cast_decode_profile.py',
        PERF/'gpu_queue.py',ROOT/'benchmarks/gpu_setup/run.py'))
    job=dict(label='adk-31b-cast-decode-profile-20261018-v1',kind='performance',gpus=list(range(6)),
        cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=1300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'cast_decode_profile_job_v1.json';save(manifest,job)
    save(HERE/'cast_decode_profile_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=1300,
        diagnostic_profile_only=True,job_sha256=sha(manifest),decision=spec['contract']))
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
        for label in state['running']:
            launch=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text())
            assert Path(f'/proc/{launch["pid"]}').exists()
        save(HERE/'cast_decode_profile_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
