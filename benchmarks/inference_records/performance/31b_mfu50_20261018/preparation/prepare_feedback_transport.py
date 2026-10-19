"""Freeze a full-grid arithmetic-preserving two-message feedback calibration."""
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
import inference_31b_feedback_transport as controller


def prepare(admit):
    proof=HERE/'Marlin_grid_probe_closed_audit_v1.json';old_audit=json.loads(proof.read_text())
    assert old_audit['full_grid_ABI_checks']=={'1':True,'1024':True} and not old_audit['local_grid_optimization_qualified']
    cpu=json.loads(Path('/tmp/feedback-Gloo-CPU-v1.log').read_text().strip().splitlines()[-1])
    assert cpu['native_Gloo_async_feedback_passed'] and all(cpu['both_works_pending_before_wait'])
    assert cpu['actual_payload_shapes']==[[6,1],[2,6]] and cpu['actual_payload_dtypes']==['torch.int64','torch.int32']
    save(HERE/'feedback_transport_Gloo_CPU_v1.json',cpu|dict(checker_sha256=sha(HERE/'check_feedback_Gloo_CPU.py'),
        module_sha256=sha(PERF/'inference_31b_feedback_transport.py'),unit_regressions=3))
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/feedback_transport_v1_prepared');prepared.mkdir(exist_ok=True)
    bundle=prepared/'code';bundle.mkdir(exist_ok=True)
    names=('inference_31b_feedback_transport.py','inference_31b_nccl_marlin_causal.py',
        'inference_adk_qat_projection_probe.py','inference_adk_qat_attention_probe.py')
    for name in names:copy(PERF/name,bundle/name)
    spec=json.loads((HERE/'NCCL_Marlin_causal_spec_v1.json').read_text())
    scope=(
        'Final acceptance stays native31BQAT/BF16 agent/SWE including long replies/useful near32K, '
        '>50% usefulBF16/FP32-reference MFU600s/all10minutes/noqualityloss and allphase/power/DRAM/PCIe evidence. '
        'Original100msstall hypothesis failed and smaller166grid failed byteidentity; preserve both. '
        'Full170grid NCCLpending M1024 took1.8159ms versus1.0952ms communicationcomplete;166grid took1.1053ms '
        'but changed11520BF16 values. Need a mechanism that freesSMs without changing native reduction partition. '
        'New local control compares CPU/Gloo async feedback with NCCL while nativeMarlin full170grid/BF16/FP32reduce/'
        'noatomics/noTF32/devicecode unchanged. Real nativePPUtils feedback schema withoutMTP: sampledIDs[6,1]int64 '
        'plus num_sampled/num_rejected[2,6]int32, two messages per transfer. Existing PP2 CPUgroup is calibration '
        'plumbing only; fullmodel would require separate ordering/thread/event integration and its own proof. '
        'CPU/GPU transports and pinned buffers warm before cases; producer GPU payloads finish before arm, '
        'then bounded100msdelay. GPU->CPU producer copies/GlooCPU transfer/CPU->GPU receiver copies all complete '
        'and both actual GPU payloads checked before a case is recorded. No token dependency or wait is removed. '
        'Fourconditions standalone,NCCLpending,NCCLcomplete,CPUpending; three rotated repetitions atM1/M1024,24cases. '
        'Same retained layer15 nativeprojection/originalweights/BF16activation repeated identically; not SWE/32K usefulwork. '
        'CUDAcompute-event timing ends before communication drain, as previous causal control; enqueue walltime '
        'and actual producer release/complete recorded. CPUworks must actually be pending at compute start. '
        'Raw payload lists and every output preserved before original bitwise native comparison; firstdifference stops. '
        'Prospective local transport qualification: all24 nativeoutputs exact/finite, exactcaseorder/two-payload '
        'schema/bytes/real>=99msproducerdelay, allCPUpendingwork flags true; nativeMarlin grid170/template/resource '
        'match in everycondition; twoNCCLbroadcast kernels in nativecommunication cases and zero in CPUcases. '
        'EveryNCCLpending M1024 kernel overlapsNCCL>=90%; CPUM1024 median<=90%NCCLpending and<=125%NCCLcomplete; '
        'CPUM1 median<=125%NCCLcomplete. Failure remains unqualified. No permodelcriticalpath or usefulMFU claim. '
        'Three newCPU cases verify nativeworkwait/copy/drainorder and failure cleanup; actual two-rank nativeGlooCPU '
        'experiment verifies bothworks pending and payloadbytes after actual100msproducerdelay, zeroGPUcontexts. '
        'One nativeNsight CUDA/NVTX/NCCL/OSRT capture, noCPUsampling/contextswitch,<=512MiB; independent process+API '
        'correlation joins and read-only CPU tensor audit needed after terminalreceipt. '
        'Expected40-100s,240schildren/360scontainer/420squeuehardbound,6CPU16GiBhost/Docker4CPU12GiB/8GiBGPUcap. '
        'Physical0receiver/5producer only; canonical0-5exclusive isolation/GPU6excluded. FIFO preserves liveowners. '
        'No hardware/power/firmware/defaultimage/service changes, no automatic model successor.')
    spec.update(bundle=str(bundle),work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/feedback_transport_v1',
        container='gemma31b-feedback-transport-v1',scope=scope,
        source_sha256={str(PERF/n):sha(PERF/n) for n in names},bundle_sha256={n:sha(bundle/n) for n in names})
    command=controller.command(spec);assert command[-4:]==['/code/inference_31b_feedback_transport.py','--worker','--spec','/work/spec.json']
    assert spec['operation_gpu_uuids']==[UUIDS[0],UUIDS[5]]
    path=HERE/'feedback_transport_spec_v1.json';save(path,spec)
    sources={Path(p) for p in spec['source_sha256']}|{path,proof,Path(__file__).resolve(),HERE/'feedback_transport_Gloo_CPU_v1.json',
        HERE/'check_feedback_Gloo_CPU.py',PERF/'test_inference_31b_feedback_transport.py',PERF/'gpu_queue.py'}
    job=dict(label='adk-31b-feedback-transport-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=6,worker_threads=2,
        max_ram_gib=16,timeout_seconds=420,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_31b_feedback_transport.py'),
        '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=scope)
    validate(job);manifest=HERE/'feedback_transport_job_v1.json';save(manifest,job)
    save(HERE/'feedback_transport_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=420,
        arithmetic_change=False,model_quality_qualified=False,local_transport_effect_pending=True,job_sha256=sha(manifest),decision=scope))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc',str(state['daemon_pid']),'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free>50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available>20*2**30
        for label in state['running']:
            launch=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text());assert Path('/proc',str(launch['pid'])).exists()
        save(HERE/'feedback_transport_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
