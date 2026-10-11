"""Default-off BF16 precision-repair diagnostic on exact retained 32K inputs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import threading
import time

HERE = Path(__file__).resolve().parent
UUID = 'GPU-1738707b-dfa6-96df-839a-a291d4272011'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    require(plan['schema'] == 'root_retained_local32K_three_plane_probe_v1'
        and all(plan[k] is True for k in ('dispatch_allowed', 'source_review_passed', 'root_authorized_once')),
        'Separate root numerical diagnostic admission')
    require(plan['worker_sha256'] == sha(__file__) and plan['gpu_uuid'] == UUID
        and os.environ.get('CUDA_VISIBLE_DEVICES') == UUID and len(os.sched_getaffinity(0)) == 1,
        'One owned physical GPU5 and one CPU')
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True', 'Pinned single-GPU allocator')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned diagnostic source changed: ' + path)
    require(not output.exists(), 'Fresh bounded diagnostic output')
    output.mkdir()
    write(output / 'executed-plan.json', plan)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s diagnostic bound')))
    signal.alarm(180)
    stop = threading.Event()

    def watch():
        while not stop.wait(.1):
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:') and int(line.split()[1]) * 1024 > 4 * 2**30:
                    os._exit(137)

    threading.Thread(target=watch, daemon=True).start()
    began = time.monotonic()
    try:
        import torch
        from safetensors.torch import load_file, save_file
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        require(torch.cuda.device_count() == 1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') == UUID.removeprefix('GPU-')
            and torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb', 'Exact GPU and Torch')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        fixture = plan['fixture']
        fd = os.open(fixture['path'], os.O_RDONLY | os.O_NOFOLLOW)
        try:
            stat = os.fstat(fd)
            identity = lambda s: [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]
            require(identity(stat) == fixture['identity'], 'Original represented-input identity')
            with os.fdopen(os.dup(fd), 'rb') as stream:
                require(hashlib.file_digest(stream, 'sha256').hexdigest() == fixture['sha256'], 'Exact retained fixture bytes')
            tensors = load_file('/proc/self/fd/' + str(fd), device='cpu')
            require(identity(os.fstat(fd)) == identity(stat), 'Closed fixture during hash/load')
        finally:
            os.close(fd)
        original = json.loads(Path(plan['original_result']).read_text())
        metrics = load('retained_metrics', HERE / 'grpo-fullcycle-small-default-20261011-numerical-worker-v1.py').metrics
        core = load('three_plane', HERE / 'grpo-fullcycle-attention-default-20261011-three-plane-v1.py').create(torch, enabled=True)
        q, k, v = [tensors['input.' + name].to('cuda').transpose(1, 2).contiguous().transpose(1, 2)
            for name in ('Q', 'K', 'V')]
        require(tuple(q.shape) == (1, 8, 32768, 256) and q.stride() == (32768*8*256, 256, 8*256, 1),
            'Actual 32K local shape and original token-major strides')
        rows = original['incoming_support_rows']
        indices = torch.tensor(rows, device='cuda')
        incoming = torch.zeros((1, 32768, 8, 256), device='cuda', dtype=torch.bfloat16)
        incoming.index_copy_(1, indices, tensors['input.sparse_gY'].to('cuda'))
        with torch.no_grad():
            full = core.forward(q, k, v, 512)
            y = full.index_select(1, indices)
            del full
            gq, gk, gv = core.vjp(q, k, v, incoming, 512)
            sampled = gq.index_select(2, indices)
            nonzero = 0
            for start in range(0, 32768, 1024):
                part = gq[:, :, start:start+1024].clone()
                for row in rows:
                    if start <= row < start+1024:
                        part[:, :, row-start] = 0
                require(bool(torch.isfinite(part).all()), 'Finite unsampled Q')
                nonzero += int(torch.count_nonzero(part))
            require(nonzero == 0, 'Exact zero unsampled Q gradients')
            signals = dict(zip(('Y', 'gQ', 'gK', 'gV'), (y, sampled, gk, gv)))
            assessed = {name: metrics(torch, signal, tensors['reference32.'+name].to('cuda'),
                tensors['alternate32.'+name].to('cuda')) for name, signal in signals.items()}
            coordinates = {name: float(signals[name][tuple(index)]) for name, index in plan['exact_scalar_coordinates'].items()}
        torch.cuda.synchronize()
        payload = output / 'candidate-signals.safetensors'
        save_file({name: value.cpu().contiguous() for name, value in signals.items()}, str(payload))
        require(payload.stat().st_size < 40 * 2**20, '40MiB new-signal output bound')
        write(output / 'result.json', dict(schema='root_retained_local32K_three_plane_result_v1',
            passed_operation_checks=True, full_forward_tokens=32768, full_VJP_tokens=32768,
            exact_original_inputs_reused=True, full_fixture_sha256=fixture['sha256'], metrics=assessed,
            exact_scalar_coordinates=coordinates, unsampled_fullQ_nonzeros=nonzero, source_sha256=plan['source_sha256'],
            operation_ledger=core.ledger, packing_ledger=core.packing_ledger, planes=3,
            proof={'path': str(payload), 'bytes': payload.stat().st_size, 'sha256': sha(payload)},
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            worker_seconds=time.monotonic()-began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            full_numerical_qualified=False, quality_qualified=False, complete_cycle_qualified=False,
            optimizer_steps=0, MFU=None, FP64_GPU_calls=0,
            scope='New arithmetic diagnostic; original FP32 references reused and unresolved coordinates retained. Two independent scalar truths checked separately.'))
    finally:
        stop.set()
        signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        require(args.plan and args.output, 'Explicit plan/output')
        run(args.plan, args.output)
    else:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
