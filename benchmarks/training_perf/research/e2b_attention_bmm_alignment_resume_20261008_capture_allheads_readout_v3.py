"""Strict CPU audit of actual head/broadcast payloads and prospective source closure."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import e2b_attention_bmm_alignment_resume_20261008_capture_allheads_v3 as worker


def read(path):
    return json.loads(Path(path).read_text())


def run(job, plan_path, manifest_path, output):
    began = time.monotonic()
    require, sha = worker.original.require, worker.original.sha
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1, 'One CPU and empty CUDA')
    plan, manifest = read(plan_path), read(manifest_path)
    rank = plan['scope']['actual_fixture_rank']
    n, heads = worker.CASES[rank]
    worker.original.plan_contract(read(worker.PREPARATIONS[rank]), plan)
    receipt, launch, capture = [read(job / path) for path in ('receipt.json', 'launch.json', 'worker/capture-result.json')]
    require(read(job / 'job.json') == manifest and read(job / 'worker/executed-plan.json') == plan, 'Actual exact source-bound execution')
    command = [str(worker.ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--run', '--plan', str(plan_path), '--output', str(job / 'worker')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 210
            and receipt['command'] == launch['command'] == command and receipt['gpus'] == launch['gpus'] == [1]
            and launch['uuids'] == [worker.UUID] and launch['environment']['CUDA_VISIBLE_DEVICES'] == worker.UUID,
            'Successful actual close, command and G1 identity')
    require(manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 16
            and manifest['max_gpu_memory_mib'] == {'1':30720} and manifest['timeout_seconds'] == 210
            and manifest['environment'] == {} and manifest['kind'] == 'diagnostic', 'Original declared capture resource allocation')
    require(launch['job_sha256'] == sha(manifest_path) and launch['source_sha256'] == manifest['source_sha256']
            and manifest['source_sha256'] == {**plan['source_sha256'], str(plan_path): sha(plan_path)}, 'Exact actual manifest source closure')
    for path, digest in manifest['source_sha256'].items():
        require(sha(path) == digest, 'Frozen source changed')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Declared archived source changed')
    require(capture['schema'] == 'e2b_attention_bmm_actual_head_capture_v3' and capture['completed'] is True
            and capture['error'] is None and capture['expected_preoptimizer_stop'] is True
            and capture['original_methods_restored'] is True and capture['plan_sha256'] == sha(plan_path)
            and capture['worker_sha256'] == sha(worker.__file__) and capture['actual_fixture_rank'] == rank
            and capture['represented_heads'] == heads and capture['incoming_QK_alias_verified'] is True,
            'Actual source, stop, restore and incoming gradient alias evidence')
    before, after = capture['owned_modules_before_arithmetic'], capture['owned_modules_at_exit']
    require(before == read(job / 'worker/owned-module-inventory-before-arithmetic.json') and before
            and str(worker.HERE / 'e2b_owner_snapshot_v2.py') in {r['path'] for r in before.values()},
            'Actual owned source inventory before arithmetic includes owner helper')
    for inventory in (before, after):
        for entry in inventory.values():
            require(plan['source_sha256'].get(entry['path']) == entry['sha256'] == sha(entry['path']), 'All actual owned imports source-pinned')
    require(all(after.get(name) == value for name, value in before.items()), 'Owned imports remain frozen after backward')
    require(capture['UUID'] == worker.UUID and capture['physical_GPU'] == 1 and capture['capability'] == [12, 0]
            and capture['CPU_affinity'] == launch['cores'] and len(launch['cores']) == 1
            and capture['torch_threads'] == capture['torch_interop_threads'] == 1
            and capture['Torch_git'] == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
            and len(set(capture['inherited_leases'])) == 2 and all(not f for f in capture['precision_flags'].values())
            and capture['peak_reserved_bytes'] <= 29 * 2**30 and capture['peak_RSS_bytes'] <= 16 * 2**30
            and capture['worker_seconds'] <= 180, 'Actual lease, precision, thread and memory/time caps')
    local = capture['local_backward']
    require(local['optimizer_updates'] == 0 and local['DDP_allreduce'] is False and local['loss_multiplier_world'] == 6
            and local['input_tokens'] == n and local['global_target_tokens'] == 672
            and local['target_tokens'] == plan['scope']['target_tokens']
            and local['initial_adapter_sha256'] == plan['initial_adapter_sha256']
            and local['trainable_tensors'] == local['finite_adapter_gradients'] == 100 and math.isfinite(local['loss']),
            'Original mask normalization, initial checkpoint and finite complete local backward')
    operations, incoming = capture['operations'], capture['incoming_gradients']
    require(len(operations) == 6 and {r['name'] for r in operations} ==
            {'forward-QK', 'forward-AV', 'backward-AV-0', 'backward-AV-1', 'backward-QK-0', 'backward-QK-1'}
            and len(incoming) == 2 and {r['name'] for r in incoming} == {'incoming-AV', 'incoming-QK'}, 'All six original contractions and both gradient entries observed')
    retained = [r for r in operations + incoming if r['retained_payload']]
    require({r['name'] for r in retained} == {'forward-AV', 'backward-QK-1', 'incoming-AV'} and len(retained) == 3,
            'Exactly the useful original payloads retained')
    incoming_qk = next(r['tensors']['gY'] for r in incoming if r['name'] == 'incoming-QK')
    dq_a = next(r['tensors']['A'] for r in operations if r['name'] == 'backward-QK-1')
    require(all(incoming_qk[key] == dq_a[key] for key in ('shape','stride','dtype','device','storage_offset')),
            'Native incoming QK metadata agrees with retained dQ A alias')
    total = 0
    for row in operations:
        a, b, y = [row['tensors'][key]['shape'] for key in ('A', 'B', 'Y')]
        require(a[2] == b[1] and y == [8, a[1], b[2]] and row['original_result_returned'] is True
                and row['original_operator'] == 'aten.bmm.default' and row['source_attention_layer'] == 4,
                'Original observed operator identity, dimensions and returned output')
    for row in retained:
        path = job / 'worker' / (row['name'] + '.safetensors')
        require(row['proof'] == dict(path=str(path), sha256=sha(path)), 'Actual retained payload SHA')
        total += path.stat().st_size
        with path.open('rb') as stream:
            size = int.from_bytes(stream.read(8), 'little')
            require(0 < size <= 65536, 'Bounded archive header')
            header = json.loads(stream.read(size))
            require(set(header) == set(row['tensors']), 'Only declared actual tensors')
            intervals = []
            for key, meta in row['tensors'].items():
                entry = header[key]
                start, end = entry['data_offsets']
                require(entry['dtype'] == 'BF16' and entry['shape'] == meta['represented_shape']
                        and meta['represented_heads'] == heads and meta['finite_checked'] is True
                        and meta['dtype'] == 'torch.bfloat16' and meta['device'] == 'cuda:0'
                        and end - start == 2 * math.prod(entry['shape']), 'Original finite represented BF16 payload')
                if meta['representation'] == 'native_zero_head_stride':
                    require(heads == list(range(8)) and meta['stride'][0] == 0 and meta['shape'] == [8, *entry['shape']], 'Actual native broadcast view')
                elif meta['representation'] == 'all_actual_heads':
                    require(heads == list(range(8)) and meta['shape'] == entry['shape'], 'All distinct actual heads retained')
                else:
                    require(meta['representation'] == 'actual_head0' and heads == [0] and meta['shape'] == [8, *entry['shape']], 'Actual geometry head0 retained')
                stream.seek(8 + size + start)
                digest, left = hashlib.sha256(), end - start
                while left:
                    block = stream.read(min(2**20, left))
                    require(block, 'Truncated actual payload')
                    digest.update(block)
                    left -= len(block)
                require(digest.hexdigest() == meta['payload_sha256'], 'Exact represented native payload digest')
                intervals.append((start, end))
            ordered = sorted(intervals)
            require(ordered[0][0] == 0 and all(a[1] == b[0] for a, b in zip(ordered, ordered[1:]))
                    and 8 + size + ordered[-1][1] == path.stat().st_size, 'Complete nonoverlapping payload archive')
    require(total == capture['archive_bytes'] <= plan['archive_max_bytes'], 'Actual protected archive budget')
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    require(hwm <= 300 * 2**20 and time.monotonic() - began <= 120, 'Bounded CPU capture audit')
    worker.original.write(output, dict(schema='e2b_attention_actual_head_capture_readout_v3',
        status='ACTUAL_SELECTED_GLOBAL_AV_DQ_HEADS_RETAINED', capture_verified=True,
        actual_fixture_rank=rank, represented_heads=heads, input_tokens=n, actual_payloads=3, archive_bytes=total,
        actual_owned_import_closure_complete=True, owned_before=before, owned_after=after,
        local_backward=local, operations=[r for r in retained if r in operations], incoming_gradients=incoming,
        incoming_QK_is_native_dQ_A=True, numerical_qualification=False, SFT_promotion=False,
        controlled_performance=False, full_six_VJP_claim=False, automatic_promotion=False,
        GPU_receipt=receipt, capture_result_sha256=sha(job / 'worker/capture-result.json'),
        CPU_affinity=sorted(os.sched_getaffinity(0)), peak_RSS_bytes=hwm, wall_seconds=time.monotonic() - began))
    print(json.dumps(dict(status='ACTUAL_SELECTED_GLOBAL_AV_DQ_HEADS_RETAINED', archive_bytes=total, represented_heads=heads)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'plan', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.job, args.plan, args.manifest, args.output)
