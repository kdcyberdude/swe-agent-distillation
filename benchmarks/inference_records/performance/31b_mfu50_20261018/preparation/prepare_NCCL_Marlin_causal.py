"""Freeze a small unchanged-operation causal test before any scheduling patch."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from prepare_policy_prefix import copy
from gpu_queue import UUIDS,validate
import inference_31b_nccl_marlin_causal as controller


def prepare(admit):
    proof=HERE/'cast_NCCL_Marlin_resource_conflict_v1.json';resource=json.loads(proof.read_text())
    assert resource['local_CTA_shared_memory_exclusion_proven'] and not resource['causal_performance_effect_qualified']
    old=json.loads((HERE/'projection_batch_gpu5_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/NCCL_Marlin_causal_v1_prepared');prepared.mkdir(exist_ok=True)
    bundle=prepared/'code';bundle.mkdir(exist_ok=True)
    names=('inference_31b_nccl_marlin_causal.py','inference_adk_qat_projection_probe.py','inference_adk_qat_attention_probe.py')
    for name in names:copy(PERF/name,bundle/name)
    nsys=Path('/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2')
    assert sha(Path(old['inputs'])/'layer15.pt')==old['inputs_sha256']['layer15.pt']
    scope=(
        'Native agent/SWE including long replies, usefulMFU>50%600s/all10minutes and noqualityloss remains final acceptance. '
        'Current trace proves localshared-memory exclusion: Marlin101376B and NCCLbroadcast98560B cannot share a5090SM102400B. '
        'Same170-block native prefill kernel has240calls each5090;GPU0/1 totals1.732/1.704timesGPU5. This is correlation, '
        'not causal performance proof. Cheaper trace/CPU resource accounting cannot establish whether pending broadcast '
        'delays unchanged GEMM completion. Test that mechanism before modifying any model scheduler/arithmetic. '
        'One retained layer15 down-projection: original31B signedINT4/group32/BF16scales and captured M1 BF16activation '
        'from the earlier synthetic1024-token diagnostic prompt. Repeat the same row at M1/M1024 for calibration only; '
        'not actual SWE prefill, useful32K occupancy, independent requests, modelquality or MFU evidence. '
        'Unchanged installed native Marlin/BF16output/FP32reduce/noatomics/noTF32 or reducedprecision reductions. '
        'PhysicalGPU0 receiver/5 producer, exactUUIDs; TP1 PP2 groups are operation plumbing, not a new serving topology. '
        'Use the native PPUtils sibling-device-group plus Torch NCCL broadcast route on a side stream. '
        'Producer sleeps a bounded100ms after host-arm acknowledgment. Compare standalone, pending broadcast and '
        'communication-complete-before-same-GEMM controls; three rotated repetitions at eachM,18measured operations. '
        'CUDA event synchronization is on the compute event only, then outstanding communication is drained; '
        'whole-device/communication synchronization must not enter pending-operation timing. Record actual producer '
        'release, enqueue CPU latency, complete output hashes/bytes and token equality. Stop on first native fixedgeometry '
        'output mismatch, preserve partials; no response/backend retries or gate relaxation. '
        'Five CPU cases cover timing/control semantics, failure drain and unsupported-mode rejection. Installed native '
        'config/timeout/group interface checked withoutGPU; actual Docker create/inspect validates the twoUUIDDeviceRequests '
        'without starting a container. Model config/input hashes and original23GBweight metadata checked; no new download '
        'or fullcheckpoint rehash. Sourcebundle frozen. One nativeNsight fullprocess trace, CUDA/NVTX/NCCL/OSRT, '
        'no CPU sampling/contextswitch, <=512MiB exports; separate process+correlation IDs required for CUDA API joins. '
        'To qualify local delay perM: all output/token checks, exact case coverage and control order, actual100msproducer '
        'wait, pending median>50ms and>2x larger control median, plus matching native Marlin/NCCL resource geometry '
        'and >=50ms observed kernel overlap in every pending trial. Otherwise retain an unqualified/refuting calibration. '
        'No whole-model criticalpath, launchchange, speedup, taskquality or50%claim. '
        'Expected60-140s including cold distributed/import/profile/export;240s twochild join,360scontainer,420squeuehardbound, '
        '6CPU16GiBhost/Docker4CPU12GiB,8GiBTorchallocatorcap each participatingGPU. '
        'ExclusiveGPUs0-5 for isolation; only0/5compute, GPU6excluded, FIFO preserves all live owners. '
        'No system/firmware/power/image/defaultservice setting change or automatic successor.')
    sources={str(PERF/n):sha(PERF/n) for n in names}
    spec=dict(operation_gpu_uuids=[UUIDS[0],UUIDS[5]],model=old['model'],inputs=old['inputs'],input_sha256=old['inputs_sha256']['layer15.pt'],
        model_config_sha256=old['model_config_sha256'],weights=old['weights'],bundle=str(bundle),
        work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/NCCL_Marlin_causal_v1',container='gemma31b-nccl-marlin-causal-v1',
        nsys_root=str(nsys),nsys_launcher_sha256=sha(nsys/'bin/nsys'),scope=scope,source_sha256=sources,
        bundle_sha256={n:sha(bundle/n) for n in names})
    command=controller.command(spec);assert command[command.index('--gpus')+1]=='"device='+UUIDS[0]+','+UUIDS[5]+'"'
    assert command[command.index('--entrypoint')+1]=='/nsys/bin/nsys' and '--sample=none' in command and '--cpuctxsw=none' in command
    assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',controller.IMAGE],text=True).strip()==controller.IMAGE
    installed_path=HERE/'NCCL_Marlin_causal_installed_CPU_v1.json'
    if not installed_path.exists():
        code=('import inspect,json; import inference_31b_nccl_marlin_causal; '
            'from vllm.config import DeviceConfig,ParallelConfig,VllmConfig; '
            'from vllm.distributed import init_distributed_environment; '
            'from vllm.distributed.parallel_state import GroupCoordinator; '
            'assert "timeout" in inspect.signature(init_distributed_environment).parameters; '
            'assert "group_desc" in inspect.signature(GroupCoordinator.make_sibling_device_group).parameters; '
            'c=VllmConfig(device_config=DeviceConfig(device="cpu"),parallel_config=ParallelConfig('
            'tensor_parallel_size=1,pipeline_parallel_size=2,data_parallel_size=1,distributed_executor_backend="mp")); '
            'assert c.model_config is None and c.parallel_config.pipeline_parallel_size==2; '
            'print(json.dumps(dict(native_interfaces_passed=True,CPU_only=True,GPU_devices=0,model_startups=0)))')
        cmd=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=256m',
            '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONPATH=/code','-e','XDG_CACHE_HOME=/tmp/cache',
            '--mount','type=bind,src='+str(bundle)+',dst=/code,readonly','--entrypoint','/usr/bin/python3',controller.IMAGE,'-B','-c',code]
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
        save(installed_path,dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,command=cmd,source_sha256=sources))
    installed=json.loads(installed_path.read_text());assert installed['returncode']==0 and installed['source_sha256']==sources
    create=['docker','create','--gpus',command[command.index('--gpus')+1],'-e','CUDA_VISIBLE_DEVICES=','--entrypoint','/usr/bin/python3',controller.IMAGE,'-B','-c','pass']
    container=subprocess.check_output(create,text=True).strip()
    try:
        devices=json.loads(subprocess.check_output(['docker','inspect','-f','{{json .HostConfig.DeviceRequests}}',container],text=True))
        assert len(devices)==1 and devices[0]['DeviceIDs']==spec['operation_gpu_uuids']
    finally:subprocess.run(['docker','rm',container],capture_output=True,check=True)
    cpu=HERE/'NCCL_Marlin_causal_CPU_v1.json';save(cpu,dict(passed=True,CPU_regressions=5,actual_Docker_device_parse_checked=True,
        stopped_container_only=True,model_startups=0,GPU_devices_started=0,command=command,DeviceRequests=devices,
        source_sha256={**sources,str(PERF/'test_inference_31b_nccl_marlin_causal.py'):sha(PERF/'test_inference_31b_nccl_marlin_causal.py'),str(installed_path):sha(installed_path)}))
    path=HERE/'NCCL_Marlin_causal_spec_v1.json';save(path,spec)
    pinned={Path(p) for p in sources}|{Path(__file__).resolve(),cpu,path,proof,installed_path,PERF/'test_inference_31b_nccl_marlin_causal.py',PERF/'gpu_queue.py'}
    job=dict(label='adk-31b-NCCL-Marlin-causal-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=6,worker_threads=2,
        max_ram_gib=16,timeout_seconds=420,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_31b_nccl_marlin_causal.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(pinned)},decision=scope)
    validate(job);manifest=HERE/'NCCL_Marlin_causal_job_v1.json';save(manifest,job)
    save(HERE/'NCCL_Marlin_causal_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=420,
        numerical_or_model_change=False,causal_effect_pending=True,job_sha256=sha(manifest),decision=scope))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc',str(state['daemon_pid']),'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending']
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',') and shutil.disk_usage(prepared).free>50*2**30
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024;assert available>20*2**30
        for label in state['running']:
            launch=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text());assert Path('/proc',str(launch['pid'])).exists()
        save(HERE/'NCCL_Marlin_causal_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
