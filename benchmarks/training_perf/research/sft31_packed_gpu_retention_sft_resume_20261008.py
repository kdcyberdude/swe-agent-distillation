"""Default-off, full selected SFT update with scoped packed-cache retention."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREP = HERE / 'sft31-packed-gpu-retention-resume-20261008-preparation-v1.json'
ADMITTED = HERE / 'sft31-packed-gpu-retention-resume-20261008-admitted-plan-v2.json'


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def instrument_source(source):
    needle = '                    loss.backward()\n'
    require(source.count(needle) == 1, 'Exact original SFT backward boundary')
    return source.replace(needle, needle + '                    _packed_update_clear()\n')


def admission(path):
    require(path.resolve() == ADMITTED, 'Exact root admitted plan path')
    prep, plan = read(PREP), read(path)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) - set(prep) == {'root_source_admission'}, 'Root source admission only')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256'):
            require(plan[key] == value, 'Protected selected recipe: ' + key)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and sha(review['path']) == review['sha256'], 'Root review pin')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP),
                                    review['path']: review['sha256']}, 'Exact source closure')
    for inventory in ('source_sha256', 'fixture_sha256'):
        for name, digest in plan[inventory].items():
            require(sha(name) == digest, 'Pinned source/fixture: ' + name)
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--mode', choices=['control', 'retain'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0}')
        return
    require(args.plan and args.mode and args.output, 'Explicit admitted plan, arm and output')
    plan = admission(args.plan)
    require(os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs']
            and len(os.sched_getaffinity(0)) == plan['budget']['CPU_threads']
            and os.environ.get('OMP_NUM_THREADS') == '4', 'All six leased GPUs and original24/4 CPU contract')
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases(tuple(range(6)))
    import torch
    rank = int(os.environ['RANK'])
    torch.cuda.set_device(rank)
    props = torch.cuda.get_device_properties(rank)
    require(str(props.uuid).removeprefix('GPU-').lower() == plan['GPU_UUIDs'][rank].removeprefix('GPU-').lower(),
            'Actual rank GPU UUID')
    allocator_cap = (plan['budget']['GPU_memory_MiB'][str(rank)] - 1024) * 2**20
    torch.cuda.set_per_process_memory_fraction(allocator_cap / props.total_memory, rank)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Bounded330s SFT worker')))
    signal.alarm(plan['budget']['worker_seconds'])
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import qat_actor_native_marlin_linear_v4 as native
    import qat_actor_eager_native_norm_forward_v2 as norms
    from sft31_packed_gpu_retention_resume_20261008 import packed_layer_retention
    # The selected worker configures these modes during policy setup. Enter the
    # facade at the same point, without changing the model or arithmetic factory.
    original_enable = native.enable_native_marlin_cpu_input_layout_cache
    active = []
    def enable():
        original_enable()
        context = packed_layer_retention(native, norms, args.mode == 'retain')
        stats, clear = context.__enter__()
        active.append((context, stats))
        namespace['_packed_update_clear'] = clear
    native.enable_native_marlin_cpu_input_layout_cache = enable
    previous_argv = sys.argv
    worker = ROOT / 'benchmarks/training_perf/sft.py'
    namespace = {'__name__': '__main__', '__file__': str(worker)}
    sys.path.insert(0, str(worker.parent))
    sys.argv = [str(worker), *[x.replace('{output}', str(args.output.resolve())) for x in plan['worker_arguments']]]
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
             torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    try:
        source = Path(plan['selected_worker_snapshot']).read_text()
        exec(compile(instrument_source(source), str(worker), 'exec'), namespace)
    finally:
        for context, stats in reversed(active):
            context.__exit__(None, None, None)
        native.enable_native_marlin_cpu_input_layout_cache = original_enable
        sys.argv = previous_argv
        require(native.enable_native_marlin_cpu_input_layout_cache is original_enable, 'Mode selector restored')
        if active:
            write(args.output / ('packed-retention-rank' + os.environ['RANK'] + '.json'), {
                'plan_sha256': sha(ADMITTED), 'mode': args.mode, 'stats': active[0][1],
                'lease_FDs': leases, 'source_sha256': plan['source_sha256'],
                'initial_flags': flags, 'scope': 'Lifetime-only selected native arithmetic; no quality reuse without identical final state',
                'actual_UUID': str(props.uuid), 'allocator_cap_bytes': allocator_cap,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(rank),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(rank),
                'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                'Torch_threads': torch.get_num_threads(),
                'final_flags': (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                    torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                'whole_model_quality_qualified': False, 'automatic_promotion': False})


if __name__ == '__main__':
    main()
