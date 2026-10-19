"""Freeze a private native-device-kernel grid reservation calibration."""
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
import inference_31b_marlin_grid_probe as controller


def prepare(admit):
    proof=HERE/'NCCL_Marlin_causal_closed_audit_v1.json';evidence=json.loads(proof.read_text())
    assert evidence['closed'] and not evidence['local_causal_delay_qualified'] and not evidence.get('audit_failure')
    build=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/Marlin_grid_v1_prepared')
    cpu=json.loads(Path('/tmp/marlin-grid-CPU-v2.log').read_text().strip().splitlines()[-1])
    assert cpu['CPU_only'] and cpu['exact_argument_forwarding_passed'] and cpu['CXX_exception_caught'] and cpu['native_export_found']
    assert cpu['shim_sha256']==sha(build/'marlin_grid.so') and cpu['source_sha256']==sha(PERF/'inference_31b_marlin_grid.cpp')
    bundle=build/'code';bundle.mkdir(exist_ok=True)
    names=('inference_31b_marlin_grid_probe.py','inference_31b_marlin_grid.py','inference_31b_marlin_grid.cpp',
        'inference_31b_nccl_marlin_causal.py','inference_adk_qat_projection_probe.py','inference_adk_qat_attention_probe.py')
    for name in names:copy(PERF/name,bundle/name)
    copy(build/'marlin_grid.so',bundle/'marlin_grid.so')
    save(HERE/'Marlin_grid_host_ABI_CPU_v1.json',cpu|dict(checker_sha256=sha(HERE/'check_Marlin_grid_CPU.py'),
        CPU_grid_regressions=4,setup_fixture_failure_retained=str(HERE/'Marlin_grid_CPU_setup_failure_v1.json')))
    spec=json.loads((HERE/'NCCL_Marlin_causal_spec_v1.json').read_text())
    scope=(
        'Final acceptance remains original31B QAT/BF16 native agent/SWE including long replies, near32K useful work, '
        '>50% usefulBF16/FP32-reference MFU for600s and all10minutes, original quality/whole-job energy. '
        'The original100ms-stall hypothesis failed its prospective50ms/2x/50ms-overlap gates. Retain that failure. '
        'Posthoc M1024 nativepending median1.8154ms versus1.1022ms communicationcomplete suggests an extra CTA wave. '
        'Pinned wheel0.30.0/gced6857af upstream wrapper hardcodes physical SMcount; installed Python utils bytes match. '
        'Read-only nm confirms exported original marlin::marlin_mm host symbol with explicit sms. '
        'New tiny CPU-built typed C++ host adapter uses exact upstream ScalarType header and calls that original symbol; '
        'all CUDA devicecode remains installed, native BF16output/FP32globalreduce/noatomics/noTF32 retained. '
        'No pointer offsets, device-property override, underallocated workspace, MPS/clock/firmware/power/image/default change. '
        'CPU verifies actual native ELF export, scalar IDs, all forwarded arguments and C++ exception capture using a stub. '
        'The initial fixture used unavailable ScalarType operator!=; failure/source retained, corrected to compare IDs. '
        'Before any smallergrid call eachM requires full170-grid shim vs native byte identity; firstfailure stops. '
        'Physical0receiver/5producer only, canonical sixcard exclusivelease for isolation; GPU6excluded. '
        'Same retained layer15 downprojection/QATweights/input/synthetic repeated M1/M1024 rows as closedcalibration; '
        'no actual SWE/32K/MFU credit. Same native PPUtils sibling-group delayed100ms TorchNCCL broadcast plumbing. '
        'Four conditions standalone,pending,communicationcomplete,reservedpending; three rotated repetitions perM,24operations. '
        'Only reservedpending M1024 changes grid170to166; M1 stays native. Physical reference1124.1TF/s unchanged. '
        'FP32 global reduction partition may change; identical compiled devicebody does not prove arithmetic identity. '
        'Retain every output before original strict byte comparison; stop on first mismatch without relaxing quality gates. '
        'Any mismatch requires higherprecision study before model admission; this strictscreen is not final quality evidence. '
        'Prospective local optimization qualification requires all24 exact native outputs/tokens, fullgrid ABI checks, '
        'exact case order, realproducerdelay>=99ms, same native kernel template/geometry except grid, concurrentNCCL '
        'covering>=90% of each pending/reserved Marlin interval, M1024 reserved median<=90% of nativepending '
        'and<=125% of communicationcomplete, M1 reserved median<=120% nativepending. Preserve failed/null gates. '
        'Native profiler instrumentation may affect timings; no whole-model or criticalpath/speedup/MFU claim. '
        'One CUDA/NVTX/NCCL/OSRT Nsight capture with process+correlation joins, <=512MiB trace. '
        'Expected40-140s; inherited240schildren/360scontainer/420squeue hardlimits,6CPU16GiBhost,4CPU12GiBDocker, '
        '8GiB allocator cap per activeGPU, <=1GiB outputs. FIFO preserves live owners; no automatic successor.')
    sources={str(PERF/name):sha(PERF/name) for name in names}
    spec.update(bundle=str(bundle),work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/Marlin_grid_probe_v1',
        container='gemma31b-marlin-grid-probe-v1',scope=scope,source_sha256=sources,
        bundle_sha256={name:sha(p) for name,p in [(n,bundle/n) for n in (*names,'marlin_grid.so')]},
        shim_sha256=cpu['shim_sha256'],native_library_sha256=cpu['native_library_sha256'])
    command=controller.command(spec);assert command[-4:]==['/code/inference_31b_marlin_grid_probe.py','--worker','--spec','/work/spec.json']
    assert spec['operation_gpu_uuids']==[UUIDS[0],UUIDS[5]]
    path=HERE/'Marlin_grid_probe_spec_v1.json';save(path,spec)
    pinned={Path(p) for p in sources}|{Path(__file__).resolve(),path,proof,HERE/'check_Marlin_grid_CPU.py',
        HERE/'Marlin_grid_host_ABI_CPU_v1.json',HERE/'Marlin_declared_source_download_v1.json',
        HERE/'Marlin_scalar_header_download_v1.json',PERF/'test_inference_31b_marlin_grid.py',PERF/'gpu_queue.py',bundle/'marlin_grid.so'}
    job=dict(label='adk-31b-Marlin-grid-probe-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=6,worker_threads=2,
        max_ram_gib=16,timeout_seconds=420,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_31b_marlin_grid_probe.py'),
        '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(pinned)},decision=scope)
    validate(job);manifest=HERE/'Marlin_grid_probe_job_v1.json';save(manifest,job)
    save(HERE/'Marlin_grid_probe_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=420,
        local_optimization_pending=True,model_quality_qualified=False,job_sha256=sha(manifest),decision=scope))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc',str(state['daemon_pid']),'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending']
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert shutil.disk_usage(build).free>50*2**30 and available>20*2**30
        for label in state['running']:
            launch=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text())
            assert Path('/proc',str(launch['pid'])).exists()
        save(HERE/'Marlin_grid_probe_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(build).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
