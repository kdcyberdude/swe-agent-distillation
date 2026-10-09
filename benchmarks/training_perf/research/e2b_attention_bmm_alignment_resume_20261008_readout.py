"""Stdlib actual receipt and retained head payload audit; no numerical promotion."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import e2b_attention_bmm_alignment_resume_20261008_capture as worker


def read(path):
    return json.loads(Path(path).read_text())


def run(job, plan_path, manifest_path, output):
    began = time.monotonic()
    require = worker.require
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1,
            'One CPU and empty CUDA readout')
    plan, manifest = read(plan_path), read(manifest_path)
    worker.plan_contract(read(worker.PREP), plan)
    require(read(job / 'job.json') == manifest, 'Actual queue manifest differs')
    receipt, launch = read(job / 'receipt.json'), read(job / 'launch.json')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and receipt['gpus'] == [1] and receipt['wall_seconds'] <= 210, 'Actual capture queue must close successfully')
    command = [str(worker.ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__).resolve()),
               '--run', '--plan', str(plan_path), '--output', str(job / 'worker')]
    require(receipt['command'] == launch['command'] == command and launch['uuids'] == [worker.UUID],
            'Actual root capture command and UUID differ')
    require(launch['job_sha256'] == worker.sha(manifest_path)
            and all(launch['source_sha256'].get(path) == digest for path, digest in manifest['source_sha256'].items()),
            'Actual launch source pins differ')
    for path, digest in manifest['source_sha256'].items():
        require(worker.sha(path) == digest, 'Frozen source changed: ' + path)
    capture = read(job / 'worker/capture-result.json')
    require(capture['completed'] is True and capture['expected_preoptimizer_stop'] is True and capture['error'] is None
            and capture['original_methods_restored'] is True and capture['plan_sha256'] == worker.sha(plan_path)
            and capture['worker_sha256'] == worker.sha(worker.__file__), 'Complete immutable actual capture required')
    require(capture['physical_GPU'] == 1 and capture['UUID'] == worker.UUID and capture['capability'] == [12, 0]
            and capture['CPU_affinity'] == launch['cores'] and len(launch['cores']) == 1
            and capture['torch_threads'] == capture['torch_interop_threads'] == 1
            and len(set(capture['inherited_leases'])) == 2 and all(not flag for flag in capture['precision_flags'].values()),
            'Actual resource, lease and precision witness differs')
    require(capture['peak_reserved_bytes'] <= 29 * 2**30 and capture['peak_RSS_bytes'] <= 16 * 2**30
            and capture['worker_seconds'] <= 180, 'Actual worker cost limits')
    local = capture['local_backward']
    require(local['optimizer_updates'] == 0 and local['DDP_allreduce'] is False and local['loss_multiplier_world'] == 6
            and local['input_tokens'] == 7437 and local['initial_adapter_sha256'] == plan['initial_adapter_sha256']
            and local['trainable_tensors'] == local['finite_adapter_gradients'] == 100
            and math.isfinite(local['loss']), 'Original local loss/backward/no-update contract')
    names = {'forward-QK', 'forward-AV', 'backward-AV-0', 'backward-AV-1', 'backward-QK-0', 'backward-QK-1'}
    require({row['name'] for row in capture['operations']} == names and len(capture['operations']) == 6
            and {row['name'] for row in capture['incoming_gradients']} == {'incoming-QK', 'incoming-AV'}
            and len(capture['incoming_gradients']) == 2, 'Every original forward/BMM backward and incoming gradient retained')
    total = 0
    for row in capture['operations'] + capture['incoming_gradients']:
        path = job / 'worker' / (row['name'] + '.safetensors')
        require(row['proof'] == {'path': str(path), 'sha256': worker.sha(path)}, 'Exact actual payload path/digest')
        total += path.stat().st_size
        with path.open('rb') as stream:
            size = int.from_bytes(stream.read(8), 'little')
            require(0 < size <= 65536, 'Bounded safetensors header')
            header = json.loads(stream.read(size))
            require(set(header) == set(row['tensors']), 'Only declared original head tensors retained')
            intervals = []
            for key, tensor in row['tensors'].items():
                entry = header[key]
                start, end = entry['data_offsets']
                require(entry['dtype'] == 'BF16' and entry['shape'] == tensor['represented_shape']
                        and tensor['represented_head'] == 0 and tensor['finite_checked'] is True
                        and tensor['dtype'] == 'torch.bfloat16' and tensor['device'] == 'cuda:0'
                        and tensor['shape'] == [8, *entry['shape']]
                        and end - start == 2 * math.prod(entry['shape']), 'Original BF16 head contract')
                intervals.append((start, end))
                stream.seek(8 + size + start)
                digest, left = hashlib.sha256(), end - start
                while left:
                    block = stream.read(min(2**20, left))
                    require(block, 'Truncated actual operand payload')
                    digest.update(block)
                    left -= len(block)
                require(digest.hexdigest() == tensor['payload_sha256'], 'Original represented payload digest')
            ordered = sorted(intervals)
            require(ordered[0][0] == 0 and all(a[1] == b[0] for a, b in zip(ordered, ordered[1:]))
                    and 8 + size + ordered[-1][1] == path.stat().st_size, 'Exact complete nonoverlapping archive')
        if row in capture['operations']:
            a, b, y = [row['tensors'][key]['shape'] for key in ('A', 'B', 'Y')]
            require(a[2] == b[1] and y == [8, a[1], b[2]] and row['original_result_returned'] is True,
                    'Actual binary contraction identity')
    require(total == capture['archive_bytes'] <= 2**30, 'Actual one-GiB archive bound')
    result = dict(schema='e2b_attention_bmm_alignment_capture_readout_v1',
                  status='ACTUAL_RANK1_FIRST_GLOBAL_BMM_OPERANDS_RETAINED', capture_verified=True,
                  actual_payloads=8, archive_bytes=total, local_backward=local,
                  operations=[dict(name=row['name'], tensors=row['tensors'], proof=row['proof']) for row in capture['operations']],
                  numerical_qualification=False, controlled_performance=False, SFT_promotion=False,
                  full_six_VJP_claim=False, automatic_promotion=False, CPU_affinity=sorted(os.sched_getaffinity(0)),
                  wall_seconds=time.monotonic() - began, GPU_receipt=receipt,
                  capture_result_sha256=worker.sha(job / 'worker/capture-result.json'))
    worker.write(output, result)
    print(json.dumps({key: result[key] for key in ('status', 'actual_payloads', 'archive_bytes', 'wall_seconds')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'plan', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.job, args.plan, args.manifest, args.output)


if __name__ == '__main__':
    main()
