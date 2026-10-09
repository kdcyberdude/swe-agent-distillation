"""CPU-only readout of the bounded current-boot CUDA copy diagnostics."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from root_ready_admissions_resume_20261009_v1 import H, sha, link, read, write

ROOT = H.parents[2]
Q = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'


def matrix(text, title, integer=False):
    start = text.index(title) + len(title)
    lines = text[start:].splitlines()
    rows = []
    for line in lines:
        fields = line.split()
        if len(fields) == 7 and fields[0].isdigit():
            assert int(fields[0]) == len(rows)
            rows.append([int(x) if integer else float(x) for x in fields[1:]])
            if len(rows) == 6:
                break
    assert len(rows) == 6 and all(math.isfinite(x) and x > 0 for row in rows for x in row)
    return rows


cases = []
for mode in ('read', 'write'):
    folder = Q / f'current_boot_peer_matrix_{mode}_resume_20261009_v2'
    job, launch, receipt = [read(folder / n) for n in ('job.json', 'launch.json', 'receipt.json')]
    actual = read(folder / 'worker/sample-receipt.json')
    assert job['kind'] == 'performance' and job['gpus'] == receipt['gpus'] == list(range(6))
    assert receipt['exit_code'] == actual['exit_code'] == 0 and not receipt['timed_out']
    assert not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 50
    assert launch['source_sha256'] == job['source_sha256']
    for digest in set(job['source_sha256'].values()):
        assert sha(folder / 'sources' / digest) == digest
    text = (folder / 'worker/sample.log').read_text()
    identities = re.findall(r'Device: (\d), .*pciBusID: ([0-9a-f]+), pciDeviceID: 0, pciDomainID:0', text)
    assert identities == [(str(i), bdf) for i, bdf in enumerate(('1', '2', '21', 'c1', 'c2', 'e1'))]
    assert len(re.findall(r'Device=\d CAN Access Peer Device=\d', text)) == 30
    enabled = matrix(text, 'P2P Connectivity Matrix', integer=True)
    assert enabled == [[1] * 6 for _ in range(6)]
    data = {'mode': mode, 'actual_job': link(folder / 'job.json'),
            'receipt': link(folder / 'receipt.json'), 'sample': link(folder / 'worker/sample.log'),
            'source_archives_verified': len(set(job['source_sha256'].values())),
            'peer_writes_GB_per_s': matrix(text, 'Unidirectional P2P=Enabled Bandwidth (P2P Writes) Matrix (GB/s)'),
            'bidirectional_aggregate_GB_per_s': matrix(text, 'Bidirectional P2P=Enabled Bandwidth Matrix (GB/s)'),
            'peer_write_GPU_completion_latency_us': matrix(text, 'P2P=Enabled Latency (P2P Writes) Matrix (us)')}
    if mode == 'read':
        data.update(peer_reads_GB_per_s=matrix(text, 'Unidirectional P2P=Enabled Bandwidth (P2P Reads) Matrix (GB/s)'),
                    peer_read_GPU_completion_latency_us=matrix(text, 'P2P=Enabled Latency (P2P Reads) Matrix (us)'))
    cases.append(data)

writes = [case['peer_writes_GB_per_s'][i][j] for case in cases for i in range(6) for j in range(6) if i != j]
reads = [cases[0]['peer_reads_GB_per_s'][i][j] for i in range(6) for j in range(6) if i != j]
ceiling = 16e9 * 16 * 128 / 130 / 8
write(H / 'current-boot-peer-matrix-resume-20261009-result-v1.json', {
    'status': 'CURRENT_BOOT_SOURCE_BOUND_COPY_DIAGNOSTICS_C0',
    'CPU_readout_UTC': datetime.now(timezone.utc).isoformat(), 'cases': cases,
    'peer_write_offdiag_GB_per_s_range': [min(writes), max(writes)],
    'peer_read_offdiag_GB_per_s_range': [min(reads), max(reads)],
    'Gen4_x16_encoding_ceiling_GB_per_s_per_direction': ceiling / 1e9,
    'observed_write_fraction_of_encoding_ceiling_range': [min(writes) * 1e9 / ceiling, max(writes) * 1e9 / ceiling],
    'limits': ['Single ordered matrix walks; source repeats five copies per bandwidth coordinate and100 tiny copies per latency coordinate.',
               'Offdiagonal bandwidth counts one directional payload. Diagonal D2D counts read plus write; bidirectional entries sum two directions.',
               'CUDA sample uses zero-filled buffers and warns that results vary with GPU Boost. It supplies no nonzero data correctness qualification.',
               'No simultaneous six-GPU fabric-cut saturation, NCCL SM transport, training bandwidth, cable error counters or hardware limit is established.',
               'Small-copy completion latency is a sample-specific scope; it cannot be substituted for NCCL readiness or remote-load latency.'],
    'hardware_limit_proven': False, 'training_or_correctness_promotion': False,
})
print('CURRENT_BOOT_SOURCE_BOUND_COPY_DIAGNOSTICS_C0')
