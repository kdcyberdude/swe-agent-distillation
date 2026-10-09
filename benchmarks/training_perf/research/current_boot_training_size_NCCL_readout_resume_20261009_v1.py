"""Independently audit current collective controls; retain physical-limit gaps."""
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import statistics
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def assess(version):
    folder = QUEUE / f'current_boot_training_size_NCCL_resume_20261009_v{version}'
    job, launch, receipt = (read(folder / name) for name in ('job.json', 'launch.json', 'receipt.json'))
    plan_path = Path(job['command'][job['command'].index('--plan') + 1])
    plan = read(plan_path)
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
    assert not receipt['timed_out'] and not receipt.get('resource_violation')
    assert receipt['wall_seconds'] <= 90
    assert job['kind'] == 'performance' and job['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6))
    assert launch['uuids'] == plan['uuids']
    assert launch['source_sha256'] == job['source_sha256'] == {**plan['source_sha256'], str(plan_path): sha(plan_path)}
    assert sha(folder / 'job.json') == launch['job_sha256']
    for digest in set(job['source_sha256'].values()):
        assert sha(folder / 'sources' / digest) == digest
    log_path = folder / 'log.txt'
    text = log_path.read_text()
    payloads = [json.loads(line) for line in text.splitlines()
                if line.startswith('{"kind": "p2p_driver_isolated_NCCL_control_worker_v1"')]
    assert len(payloads) == 1
    result = payloads[0]
    assert result['status'] == 'synthetic_control_pass'
    assert result['requested_global_buffer_bytes'] == plan['requested_global_buffer_bytes']
    ranks = result['per_rank']
    assert [rank['rank'] for rank in ranks] == list(range(6))
    assert [rank['uuid'] for rank in ranks] == plan['uuids']
    links = re.findall(r'Channel \d+/\d+ : (\d+)\[\d+\] -> (\d+)\[\d+\] via (\S+)', text)
    assert links and all(link[2].startswith('P2P/CUMEM') for link in links)
    assert {int(link[0]) for link in links} == {int(link[1]) for link in links} == set(range(6))
    rows = []
    for index, first in enumerate(ranks[0]['rows']):
        values = [rank['rows'][index] for rank in ranks]
        for value in values:
            assert value['integer_exact_BF16_pattern_passes'] == 7
            assert len(value['timings_seconds']) == 5
            assert all(math.isfinite(t) and t > 0 for t in value['timings_seconds'])
            assert all(value[key] == first[key] for key in
                       ('operation', 'requested_global_buffer_bytes', 'actual_global_buffer_bytes', 'source_bytes_each_rank'))
        seconds = statistics.median(max(value['timings_seconds'][repeat] for value in values) for repeat in range(5))
        global_bytes = first['actual_global_buffer_bytes']
        assert global_bytes == max(1, first['requested_global_buffer_bytes'] // 12) * 12
        factor = 2 if first['operation'] == 'all_reduce' else 1
        ring_bytes = factor * global_bytes * 5 / 6
        rows.append({'operation': first['operation'], 'requested_global_bytes': first['requested_global_buffer_bytes'],
                     'actual_global_bytes': global_bytes, 'source_bytes_each_rank': first['source_bytes_each_rank'],
                     'median_max_rank_completion_seconds': seconds,
                     'ideal_ring_send_and_receive_bytes_each_rank': ring_bytes,
                     'ideal_ring_payload_GB_per_second': ring_bytes / seconds / 1e9})
    assert len(rows) == 12
    return {'version': version, 'receipt': {'path': str(folder / 'receipt.json'), 'sha256': sha(folder / 'receipt.json')},
            'log': {'path': str(log_path), 'sha256': sha(log_path)}, 'actual_NCCL_version': result['nccl_version'],
            'actual_torch_version': result['torch_version'], 'logged_P2P_CUMEM_links': len(links), 'rows': rows,
            'nonzero_integer_BF16_checks': 6 * 12 * 7,
            'max_Torch_reserved_bytes': max(rank['cuda_peak_reserved_bytes'] for rank in ranks),
            'scope': 'Exact dominant training AG byte sizes' if version == 3 else 'Half-size transport control; original unit error retained'}


def main():
    resource.setrlimit(resource.RLIMIT_AS, (256 * 2**20, 256 * 2**20))
    start = time.monotonic()
    result = {'status': 'CURRENT_BOOT_NONZERO_BF16_COLLECTIVE_CONTROLS_SOURCE_AND_RESOURCES_PASS',
              'cases': [assess(2), assess(3)],
              'retained_v1_resource_failure': read(QUEUE / 'current_boot_training_size_NCCL_resume_20261009_v1/receipt.json'),
              'limits': ['Five completion samples per case after two warmups, with original rank-pattern checks and barriers.',
                         'NCCL transport and nonzero synthetic collective patterns qualified; no floating-point training-gradient qualification.',
                         'Ideal-ring payload rates are modeled algorithmic send/receive, not measured riser-wire bytes or mandatory physical cut traffic.',
                         'No overlapped H2D/model compute, rank readiness, all-update traffic or hardware-limited training claim.'],
              'hardware_limit_proven': False, 'training_or_quality_promotion': False}
    result['CPU'] = {'seconds': time.monotonic() - start, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    out = HERE / 'current-boot-training-size-NCCL-resume-20261009-readout-result-v1.json'
    with out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'cases': result['cases'][-1]['rows'], 'CPU': result['CPU']}))


if __name__ == '__main__':
    main()
