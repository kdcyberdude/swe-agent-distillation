"""Independent no-framework source/receipt/native BF16 archive binding."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
STEM = 'low-precision-fp8-fp4-resume-20261009-'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/low_precision_native_wide_down_capture_resume_20261009_gpu1_v4'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    path = Path(path)
    require(path.stat().st_size <= 2**20, 'Bounded scalar readout input')
    return json.loads(path.read_text())


def pin(path):
    return dict(path=str(path.resolve()), sha256=sha(path))


def run(output):
    began = time.monotonic()
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU46, empty CUDA')
    manifest = read(JOB / 'job.json')
    launch = read(JOB / 'launch.json')
    receipt = read(JOB / 'receipt.json')
    actual = read(JOB / 'worker/capture-result.json')
    plan_path = HERE / (STEM + 'capture-admitted-plan-v4.json')
    plan = read(plan_path)
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
            and receipt['gpus'] == [1] and receipt['wall_seconds'] <= 210, 'Original terminal C0 capture receipt')
    require(launch['job_sha256'] == sha(JOB / 'job.json')
            and manifest['source_sha256'] == {**plan['source_sha256'], str(plan_path): sha(plan_path)},
            'Actual queued manifest and AP source closure')
    require(manifest['gpus'] == [1] and manifest['cpu_threads'] == manifest['worker_threads'] == 1
            and manifest['max_ram_gib'] == 16 and manifest['timeout_seconds'] == 210
            and manifest['max_gpu_memory_mib'] == {'1': 30720}, 'Original allocated resource limits')
    source_checks = 0
    for path, digest in manifest['source_sha256'].items():
        require(sha(path) == digest and sha(JOB / 'sources' / digest) == digest, 'Actual frozen source/archive identity')
        source_checks += 1
    require(actual['completed'] and actual['expected_preoptimizer_stop'] and actual['error'] is None
            and actual['original_methods_restored'] and actual['physical_GPU'] == 1
            and actual['capability'] == [12, 0] and actual['plan_sha256'] == sha(plan_path),
            'Complete original current local native capture')
    require(actual['new_FP64_operations'] == actual['new_FP32_reference_operations'] == actual['low_precision_kernel_calls'] == 0,
            'No reference or candidate kernel computation')
    require(actual['worker_seconds'] <= 180 and actual['peak_RSS_bytes'] <= 16 * 2**30
            and actual['peak_reserved_bytes'] <= 30720 * 2**20
            and len(actual['CPU_affinity']) == 1 and actual['torch_threads'] == actual['torch_interop_threads'] == 1,
            'Actual worker resource caps')
    local = actual['local_backward']
    require(local['loss'] == plan['expected_local_loss'] == 4.361523628234863
            and local['initial_adapter_sha256'] == plan['initial_adapter_sha256']
            and local['global_target_tokens'] == 672 and local['loss_multiplier_world'] == 6
            and local['input_tokens'] == 7437 and local['target_tokens'] == 366
            and local['finite_adapter_gradients'] == local['trainable_tensors'] == 100
            and local['optimizer_updates'] == 0 and local['DDP_allreduce'] is False,
            'Actual original local source/objective/backward contract')
    entry = actual['linear_entry']
    require(entry['observed_raw_local_loss'] == local['loss'] and entry['native_operator'] == 'aten.mm.default'
            and entry['original_native_operator_called_once'] and entry['original_native_result_returned']
            and entry['original_weight_alias_verified'] and entry['saved_tensor_unpack_accesses'] == 0
            and entry['original_forward_method_changed'] is False and entry['incoming_replaced'] is False,
            'Native operator/alias/incoming-gradient observation')
    for inventory in (read(JOB / 'worker/owned-module-inventory-before-arithmetic.json'), actual['owned_modules_at_exit']):
        for row in inventory.values():
            require(plan['source_sha256'].get(row['path']) == row['sha256'], 'Actual imported owned source pinned')
    require(len(actual['operations']) == len(actual['incoming_gradients']) == 1, 'One original native represented operation')
    operation = actual['operations'][0]
    archive = JOB / 'worker/native-wide-down.safetensors'
    require(operation['proof']['path'] == str(archive) and sha(archive) == operation['proof']['sha256'], 'Native archive identity')
    require(archive.stat().st_size == actual['archive_bytes'] <= 2**30, 'Native archive byte budget')
    with archive.open('rb') as stream:
        header_bytes = struct.unpack('<Q', stream.read(8))[0]
        require(header_bytes <= 2**20, 'Bounded native tensor archive header')
        header = json.loads(stream.read(header_bytes))
        data_start = 8 + header_bytes
        shapes = dict(X=[1,7437,12288],W=[1536,12288],Y=[1,7437,1536],gY=[1,7437,1536],gX=[1,7437,12288])
        require(set(header) == set(shapes) == set(operation['tensors']), 'Only five declared actual BF16 tensors')
        checks = {}
        logical_bytes = 0
        previous_end = 0
        for name, descriptor in sorted(header.items(), key=lambda row: row[1]['data_offsets'][0]):
            metadata = operation['tensors'][name]
            elements = 1
            for size in shapes[name]:
                elements *= size
            begin, end = descriptor['data_offsets']
            require(descriptor['dtype'] == 'BF16' and descriptor['shape'] == shapes[name]
                    and metadata['shape'] == metadata['represented_shape'] == shapes[name]
                    and metadata['dtype'] == 'torch.bfloat16' and metadata['finite'] is True
                    and begin == previous_end and end - begin == elements * 2, 'Actual BF16 represented schema: ' + name)
            stream.seek(data_start + begin)
            digest = hashlib.sha256()
            remaining = end - begin
            while remaining:
                block = stream.read(min(remaining, 2**20))
                require(bool(block), 'Complete tensor payload: ' + name)
                digest.update(block)
                remaining -= len(block)
            require(digest.hexdigest() == metadata['payload_sha256'], 'Actual native tensor payload identity: ' + name)
            logical_bytes += end - begin
            previous_end = end
            checks[name] = dict(shape=shapes[name], dtype='BF16', bytes=end-begin, payload_sha256=digest.hexdigest(),
                                finite_evidence='Native retained worker finite check; CPU readout hashes bytes and does not recompute values.')
        require(data_start + previous_end == archive.stat().st_size and logical_bytes == 448985088,
                'Complete native archive and expected logical byte total')
    require(all(name not in sys.modules for name in ('torch','numpy','triton','transformer_engine')),
            'Independent no-framework readout')
    require(time.monotonic() - began <= 30, 'Bounded no-framework readout cost')
    result = dict(status='ACTUAL_CURRENT_NATIVE_BF16_WIDE_DOWN_FIXTURE_PROVENANCE_PASS',
        created_utc=datetime.now(timezone.utc).isoformat(), receipt=pin(JOB/'receipt.json'), launch=pin(JOB/'launch.json'),
        queued_manifest=pin(JOB/'job.json'), admitted_plan=pin(plan_path), capture_runtime=pin(JOB/'worker/capture-result.json'),
        native_archive=pin(archive), arrays=checks, represented_logical_bytes=logical_bytes, actual_archive_bytes=archive.stat().st_size,
        local_raw_loss=local['loss'], global_loss_contribution=local['loss']/6, original_global_target_tokens=672,
        original_initial_adapter_sha256=local['initial_adapter_sha256'], original_native_operator_and_weight_alias_verified=True,
        actual_owned_before_and_exit_source_inventories_pass=True, source_and_archives_checked=source_checks,
        whole_six_update_or_training_quality_claim=False, numerical_qualification=False, controlled_performance_claim=False,
        FP8_or_FP4_measurement=False, new_FP64_operations=0, new_FP32_reference_operations=0, framework_imports=0, GPU_calls=0,
        wall_seconds=time.monotonic()-began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_affinity=[46], math_threads=1,
        next='Prepare BF16-control versus FP8 forward+input-VJP operation screens on these exact represented inputs, preserving original quality requirements and exposing quantization/packing costs; no automatic dispatch.')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], result=pin(output), archive=pin(archive), logical_bytes=logical_bytes,
                          wall_seconds=result['wall_seconds'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path, default=HERE/(STEM+'native-capture-readout-result-v4.json'))
    args = parser.parse_args()
    if args.run:
        run(args.output)
    else:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"payload_reads":0}')
