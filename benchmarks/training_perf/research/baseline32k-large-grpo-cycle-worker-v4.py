"""Default-off original complete-K6 update with earned native resident setup."""
import argparse
from contextlib import contextmanager
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENTRY = Path(__file__).resolve()
PREP = HERE / 'baseline32k-large-grpo-cycle-learner-PREP-v4.json'
AP = HERE / 'baseline32k-large-grpo-cycle-learner-admitted-v4.json'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_plan(prep, plan):
    capacity.require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan) == set(prep) | {'root_admission'}
        and all(plan[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed')),
        'Root exact protected original complete-K6 learner source/input/cost packet')
    capacity.require(plan['operation']['context_cap'] == 32768
        and plan['operation']['recipe'] == 'large_grpo_original_K6_update'
        and plan['operation']['genuine_Adam'] is True
        and plan['original_update']['maximum_segment_tokens'] == 32768
        and plan['original_update']['learning_rate'] == 1e-5
        and not plan['original_update']['backward_only']
        and not plan['original_update']['preflight'], 'Original real update without objective or context substitution')
    return plan


_capacity = load(HERE / 'baseline32k-large-grpo-capacity-worker-v2.py', 'original_capacity_support')
_namespace = dict(vars(_capacity), ENTRY=ENTRY, PREP=PREP, AP=AP, validate_plan=validate_plan)
for _name, _value in vars(_capacity).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_capacity):
        _bound = FunctionType(_value.__code__, _namespace, _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        _namespace[_name] = _bound
_namespace['validate_plan'] = validate_plan
capacity = SimpleNamespace(**_namespace)
admission, read, write, sha, rank_leases = capacity.admission, capacity.read, capacity.write, capacity.sha, capacity.rank_leases
queue_sources, require = capacity.queue_sources, capacity.require


def run(plan, output):
    rank = int(os.environ['LOCAL_RANK'])
    require(rank in range(6) and os.environ['WORLD_SIZE'] == '6'
        and os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['GPU_UUIDs']
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and not os.environ.get('PYTORCH_ALLOC_CONF') and not os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
        'Exact original six-rank UUIDs/default allocator/current arithmetic environment')
    parent = os.getppid()
    require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
        and os.getppid() == parent, 'Bounded rank parent-death teardown')
    config = read(output / 'config.json')
    ticks = int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
    write(output / f'rank{rank}.boot.json', dict(rank=rank, pid=os.getpid(), pgid=os.getpgrp(),
        proc_start_ticks=ticks, token=config['token']))
    deadline = time.monotonic() + 3
    while not (output / 'launch.json').exists() and time.monotonic() < deadline:
        time.sleep(.02)
    witness = rank_leases(output, plan)
    write(output / f'rank{rank}.leases.json', witness)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original GRPO learner worker bound')))
    signal.alarm(plan['cost']['worker_seconds'])
    began = time.monotonic()
    ready = output / 'actual-six-rank-counter-ready.json'
    deadline = time.monotonic() + 180
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(.05)
    require(ready.exists(), 'Actual six-rank passive counters must be ready before CUDA startup')
    barrier = read(ready)
    require(barrier['counter_ready'] is True and barrier['root_controller_pid'] == config['controller_pid']
        and barrier['token'] == config['token'], 'Actual source-bound parent counter barrier')
    runtime_factory = None
    modules = None
    update_start = None
    try:
        sys.path[:0] = [str(ROOT / 'grpo_workstation_lab/adapters'), str(ROOT / 'benchmarks'), str(HERE)]
        import torch
        import torch.distributed as dist
        from torch.distributed.fsdp import fully_shard
        import qat_bf16_recomputed_policy_v25 as native_factory
        import qat_bf16_recomputed_policy_v1 as initializer
        import qat_actor_native_marlin_linear_v4 as native
        import gemma_tiled_efficient_training_v8 as original_attention
        import qat_actor_eager_native_norm_forward_v2 as original_norm
        import qat_bf16_softcap_logprobs_v1 as original_head
        import resum_grpo_training_v1 as original_learner
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(rank)
        require(str(torch.cuda.get_device_properties(rank).uuid).lower().removeprefix('gpu-')
            == plan['GPU_UUIDs'][rank].lower().removeprefix('gpu-'), 'Original physical UUID at logical rank')
        cap = plan['cost']['allocator_bytes'][str(rank)]
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(rank).total_memory, rank)
        torch.use_deterministic_algorithms(False, warn_only=False)
        matmul = torch.backends.cuda.matmul
        matmul.allow_tf32 = matmul.allow_bf16_reduced_precision_reduction = matmul.allow_fp16_reduced_precision_reduction = False
        files = dict(bootstrap='sft31-32k-context-resume-20261011-grouped-owner-bootstrap-v1.py',
            cursor='sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py',
            transport='sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py',
            decode='sft31_w4_input_vjp_v1.py', scheduler='grpo-fullcycle-large-default-20261011-fullmodel-v1.py',
            norm_storage='grpo-fullcycle-root-default-20261011-norm-retirement-v1.py',
            unused_kv='baseline32k-large-unused-kv-v1.py',
            sentinels='grpo-fullcycle-large-default-20261011-sentinels-v1.py',
            resident='baseline32k-large-grpo-cycle-resident-v2.py',
            attention='baseline32k-large-grpo-cycle-attention-v1.py')
        modules = SimpleNamespace(**{name: load(HERE / filename, 'original_GRPO_' + name)
                                     for name, filename in files.items()})
        grouped_path = HERE / 'sft31-32k-context-resume-20261011-grouped-native-forward-v1.py'
        grouped = dict(vars(gemma))
        exec(compile(grouped_path.read_text(), str(grouped_path), 'exec'), grouped)
        modules.grouped_forward, modules.capacity = grouped['forward'], _capacity
        modules.original_norm, modules.original_attention = original_norm, original_attention
        modules.attention_registry = ALL_ATTENTION_FUNCTIONS
        runtime_factory = load(HERE / 'baseline32k-large-grpo-cycle-factory-v1.py', 'original_GRPO_factory').create(
            torch, dist, fully_shard, native_factory, initializer.init_policy, native, modules,
            allocator_cap_bytes=cap, attempt_id=plan['root_admission']['attempt_id'], enabled=True)
        learner = load(HERE / 'baseline32k-large-grpo-cycle-learner-v3.py', 'original_GRPO_learner').bind(
            original_learner, original_head, runtime_factory, runtime_factory.execution,
            runtime_factory.guard, runtime_factory.frozen_fingerprints, runtime_factory.gradient_mean_allreduce,
            queue_witness=lambda args: rank_leases(output, plan), GPU_UUIDs=plan['GPU_UUIDs'],
            queue_attempt_id=plan['root_admission']['attempt_id'], enabled=True)
        learner.update.__globals__['SOURCE_RECORD'] = HERE / 'baseline32k-large-grpo-cycle-source-record-v4.json'
        learner.update.__globals__['ADMISSIONS'] = HERE / 'baseline32k-large-grpo-cycle-admissions-v4.json'
        modules.resident.bind_schedule(learner, enabled=True)
        arguments = dict(plan['original_update'])
        for key in ('base', 'rollouts', 'provenance', 'output', 'resume'):
            arguments[key] = None if arguments[key] is None else Path(arguments[key])
        update_start = modules.resident.anchor()
        learner.update(SimpleNamespace(**arguments))
        update_end = modules.resident.anchor()
        callbacks = runtime_factory.live.callbacks
        update_file = arguments['output'] / f'update-rank{rank}.json'
        updated = read(update_file) if update_file.exists() else None
        write(output / f'rank{rank}.result.json', dict(rank=rank,
            learner_elapsed_seconds=time.monotonic()-began,
            original_update_output=None if updated is None else dict(path=str(update_file), sha256=sha(update_file)),
            optimizer_steps=0 if updated is None else updated['optimizer_steps'],
            zero_variance_skip=updated is None and callbacks is None,
            completed_resident_passes=[] if callbacks is None else callbacks.completed_passes,
            passive_temporal_ledger=dict(update_start=update_start, update_end=update_end, **modules.resident.snapshot()),
            raw_cleanup_complete=runtime_factory.live.closed,
            numerical_qualified=False, pilot_training_quality_qualified=False, broader_quality_qualified=False,
            complete_cycles=0, MFU=None, physical_bandwidth=None,
            scope='Original complete-K6 real learner update/export/reload stage only. Parent must join fresh collection, actual phase counters and restore/handoff evidence before a complete-cycle claim.'))
        signal.alarm(0)
    except BaseException as error:
        write(output / f'rank{rank}.failure.json', dict(rank=rank, passed=False,
            error=type(error).__name__ + ': ' + str(error), seconds=time.monotonic()-began,
            retained_until_process_teardown=True, optimizer_or_complete_cycle_qualification=False,
            passive_temporal_ledger=None if modules is None else dict(update_start=update_start, failure_end=modules.resident.anchor(), **modules.resident.snapshot())))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_Docker_framework_calls":0,"complete_cycle_qualified":false}')
        return
    run(admission(args.plan), args.output.resolve())


if __name__ == '__main__':
    main()
