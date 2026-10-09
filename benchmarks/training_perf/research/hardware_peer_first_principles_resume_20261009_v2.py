"""Read-only current-boot PCIe/P2P evidence; no CUDA calls or driver changes."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OLD = ROOT / 'benchmarks/results/gpu_setup/driver615/patched615-final-arm-verified.json'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_equivalent_quality_mapped8_resume_20261008_v1'
BDFS = ('01', '02', '21', 'c1', 'c2', 'e1')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    path = Path(path)
    return path.read_text().strip() if path.exists() else None


def command(argv):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=15)
    return dict(argv=argv, exit_code=result.returncode,
                stdout=result.stdout, stderr=result.stderr)


def main():
    resource.setrlimit(resource.RLIMIT_AS, (128*2**20, 128*2**20))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    start = time.monotonic()
    old = json.loads(OLD.read_text())
    boot = read('/proc/sys/kernel/random/boot_id')
    peers = []
    for index, bus in enumerate(BDFS):
        endpoint = Path('/sys/bus/pci/devices') / ('0000:'+bus+':00.0')
        resolved = endpoint.resolve()
        lineage = []
        for node in (resolved, *resolved.parents):
            if not (node/'vendor').exists():
                continue
            lineage.append(dict(BDF=node.name, **{key: read(node/key) for key in (
                'vendor', 'device', 'current_link_speed', 'current_link_width',
                'max_link_speed', 'max_link_width')}))
        bar = read(endpoint/'resource').splitlines()[1].split()
        low, high, flags = (int(value, 16) for value in bar)
        peers.append(dict(physical_GPU=index, lineage=lineage,
            iommu_group=str((endpoint/'iommu_group').resolve()),
            iommu_domain_type=read(endpoint/'iommu_group/type'),
            BAR1=dict(start=low, end=high, flags=flags,
                      aperture_bytes=high-low+1 if low else 0)))
    libcuda = Path('/usr/lib/x86_64-linux-gnu/libcuda.so.1').resolve()
    log = (JOB/'log.txt').read_text()
    transport = [line for line in log.splitlines()
        if 'via P2P/CUMEM' in line or 'NCCL_P2P_LEVEL set' in line]
    sources = [Path(__file__).resolve(), OLD, JOB/'log.txt', JOB/'receipt.json',
        Path(__file__).with_name('hardware_peer_first_principles_resume_20261009_v1.py'),
        HERE/'hardware-peer-first-principles-resume-20261009-snapshot-v1.json',
        ROOT/'benchmarks/results/gpu_setup/riser-layout.json',
        ROOT/'benchmarks/gpu_setup/prepare_driver.py',
        ROOT/'benchmarks/results/gpu_setup/driver615/patched-source/README.md',
        ROOT/'benchmarks/results/gpu_setup/driver615/patched-source/patch-libcuda-p2p.py']
    result = dict(schema='hardware_peer_first_principles_current_boot_v1',
        current_boot=boot, historical_boot=old['boot_id'],
        historical_transport_measurement_is_current_boot=boot == old['boot_id'],
        current_driver=dict(loaded=read('/proc/driver/nvidia/version'),
            loaded_srcversion=read('/sys/module/nvidia/srcversion'),
            on_disk_module_srcversion=command(['modinfo','-F','srcversion','nvidia']),
            libcuda_path=str(libcuda), libcuda_sha256=sha(libcuda),
            parameters=read('/proc/driver/nvidia/params')),
        cmdline=read('/proc/cmdline'), endpoints=peers,
        commands=[command(argv) for argv in (
            ['lscpu'], ['nvidia-smi','topo','-m'],
            ['nvidia-smi','topo','-p2p','r'], ['nvidia-smi','topo','-p2p','w'],
            ['nvidia-smi','--query-gpu=index,name,uuid,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max','--format=csv,noheader'])],
        actual_training_transport=dict(job=str(JOB), lines=transport,
            capability_matrix_alone_is_not_transport_proof=True,
            channels_are_mapping_evidence_not_wire_byte_or_bandwidth_counters=True),
        model=dict(driver_fork_commit='c8bff5400e2fc8bda4cb9a141fb596aad607a35f',
            mapping='Patched kernel static BAR1 maps usable peer VRAM; mixed-generation libcuda predicates permit peer setup. NCCL P2P/CUMEM shares mapped buffers across processes.',
            physical_path='GPU endpoint -> riser PCIe link -> upstream AMD root port -> CPU PCIe fabric -> peer root port/link -> peer BAR1/VRAM. No NVLink is reported.',
            link_limit='Every exposed upstream max_link_speed is16GT/s and width16. 5090 endpoint32GT/s alone does not establish an end-to-end Gen5 path. Idle current speed may downclock.',
            gen4_x16_encoding_GBps_per_direction=16e9*16*(128/130)/8/1e9,
            encoding_bound_excludes='TLP/DLLP framing, headers, credits, read completions, implementation efficiency and shared fabric contention.',
            BAR1_capacity_is_not_bandwidth=True,
            unknown=['Riser cable SKU/length/signal margin', 'Why firmware/root ports expose Gen4; hardware versus firmware configuration',
                'Shared CPU PCIe fabric sustainable simultaneous capacity',
                'Current physical directional bytes and exposed peer critical-path wait',
                'Per-operation sustainable precision-specific compute and DRAM roof']),
        optimization_contract=dict(resource_lower_bounds=[
            'Useful FLOPs / measured throughput for the actual precision, shapes and GPU',
            'Necessary DRAM bytes / sustainable measured GPU DRAM bandwidth',
            'All peer and host bytes crossing each shared fabric cut / sustainable cut bandwidth',
            'Unavoidable serialized dependency latency'],
            combine='Use maximum for truly overlapping resource bounds and add only serialized dependency costs; avoid counting nested timings twice.',
            next_actions='Join source-bound complete-update traces to transfers and producer readiness; reduce unnecessary bytes/recomputation/serial launches before tuning collectives or fusing measured kernels.',
            absolute_hardware_limit_established=False),
        source_sha256={str(path):sha(path) for path in sources},
        resource=dict(CPU_affinity=sorted(os.sched_getaffinity(0)), seconds=time.monotonic()-start,
            peak_RSS_bytes=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024,
            rusage_historical_HWM_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            RSS_measurement='Current executed process VmHWM; rusage may include pre-exec inherited high-water mark',
            AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            CUDA_calls=0, driver_or_BIOS_mutations=0, GPU6_experiment_calls=0))
    path = HERE/'hardware-peer-first-principles-resume-20261009-snapshot-v2.json'
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(path=str(path), sha256=sha(path),
        current_boot=boot, prior_boot=old['boot_id'], resource=result['resource'])))


if __name__ == '__main__':
    main()
