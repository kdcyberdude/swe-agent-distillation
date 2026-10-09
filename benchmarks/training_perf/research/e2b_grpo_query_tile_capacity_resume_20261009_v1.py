"""Retained one-head query128 screen; no model load or learner admission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / 'benchmarks/gpu_setup')]
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
POLICY = dict(BF16_ULP_multiplier=1.5, global_RMS_allowance=1e-6,
              each_row_relative_RMSE=.0045, exact_zero_row_budget=0.)
RESOURCE = dict(physical_GPU=0, UUID=UUID, capability=[12, 0], CPU=1, math=1,
                RAM_GiB=8, GPU_MiB=4096, allocator_GiB=3.5,
                worker_seconds=90, queue_seconds=110, retained_MiB=128)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def protected(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and plan['hold_reason'] is None and set(plan) - set(prep) == {'root_source_admission'},
            'Explicit root admission required before payloads, leases or frameworks')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Prepared field changed: ' + key)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'}
            and plan['source_sha256'] == {**prep['source_sha256'], review['path']: review['sha256']},
            'Exact prepared source closure plus one root review required')
    require(plan['tokens'] == 7437 and plan['head'] == 0 and plan['query_tile'] == 128
            and plan['numerical_policy'] == POLICY and plan['resource'] == RESOURCE,
            'Fixed retained-input, numerical and resource policy required')


def run(plan_path, output):
    started = time.monotonic()
    plan = read(plan_path)
    protected(read(plan['preparation']), plan)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID and len(os.sched_getaffinity(0)) == 1
            and not output.exists(), 'Leased GPU0, one CPU and fresh output required')
    output.mkdir()
    write(output / 'executed-plan.json', plan)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Retained query128 screen90s')))
    signal.setitimer(signal.ITIMER_REAL, RESOURCE['worker_seconds'])
    result = dict(completed=False, error=None, numerical_policy=POLICY, resource=RESOURCE,
                  metrics={}, memory={}, retained_arrays=[], timings=[], timing_dispatched=False,
                  one_head_numerical_screen_pass=False, current_native_reference_pass=False,
                  candidate_reference_pass=False, saved_tensor_ledger={},
                  new_FP64_GEMMs=0, model_loads=0, learner_updates=0,
                  GRPO_fixture=False, all_head_shared_KV_qualified=False,
                  long_context_capacity_qualified=False, training_quality_qualified=False,
                  broader_quality_qualified=False, controlled_whole_job_performance=False,
                  automatic_promotion=False)
    torch = None
    flags, previous = [], []
    native = None
    previous_calls = None
    try:
        for path, digest in plan['source_sha256'].items():
            require(sha(path) == digest, 'Frozen source changed: ' + path)
        prior = read(plan['earned_evidence']['full_VJP_result']['path'])
        audit = read(plan['earned_evidence']['independent_readout']['path'])
        require(prior['completed'] and prior['identity_join_pass'] and prior['precision_flags_restored']
                and prior['native_extension_restored'] and prior['first_candidate_strict_failure_head'] == 0
                and audit['status'] == 'CURRENT_JOINED_FULL_F64_VJP_STRICT_FAILURE_RETAINED'
                and prior['numerical_policy'] == audit['policy'] == POLICY,
                'Earned represented-input joins and unchanged reference policy required')
        for link in plan['input_files']:
            require(Path(link['path']).stat().st_size == link['bytes'] and sha(link['path']) == link['sha256'],
                    'Retained represented input/reference changed')
        from e2b_actor_density_v1 import inherited_leases, LAB, sample
        from e2b_owner_snapshot_v2 import check_owners
        leases = inherited_leases((0,))
        baseline = sample(LAB)
        base_used = baseline['gpus'][0]['memory_mib']
        require(all(row['type'] == 'G' for row in baseline['gpus'][0]['owners']), 'Foreign compute owner')

        def gate():
            current, _ = check_owners(os.getpid(), (0,), baseline, output)
            require(current['gpus'][0]['memory_mib'] - base_used <= RESOURCE['GPU_MiB']
                    and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= RESOURCE['RAM_GiB'] * 2**30
                    and time.monotonic() - started <= RESOURCE['worker_seconds'], 'Declared screen resource cap exceeded')
            require(sum(p.stat().st_size for p in output.iterdir() if p.is_file()) <= RESOURCE['retained_MiB'] * 2**20,
                    'Retained128MiB envelope exceeded')
            return current

        import numpy as np
        import torch as torch_module
        from safetensors import safe_open
        from types import SimpleNamespace
        from e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1 import full_metric
        import e2b_attention_candidate_v2_integration as native_module
        import e2b_grpo_query_tile_capacity_resume_20261009_kernel_v1 as candidate
        torch, native = torch_module, native_module
        previous_calls = native._active_calls
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        require(torch.__version__ == plan['vendor_versions']['torch'] and torch.version.git_version == plan['Torch_git']
                and torch.cuda.device_count() == 1 and list(torch.cuda.get_device_capability(0)) == RESOURCE['capability'],
                'Pinned Torch and one SM120 GPU0 required')
        flags = [(torch.backends.cuda.matmul, key) for key in ('allow_tf32', 'allow_bf16_reduced_precision_reduction', 'allow_fp16_reduced_precision_reduction')]
        flags.append((torch.backends.cudnn, 'allow_tf32'))
        previous = [getattr(owner, key) for owner, key in flags]
        for owner, key in flags:
            setattr(owner, key, False)
        torch.cuda.set_per_process_memory_fraction(RESOURCE['allocator_GiB'] * 2**30 / torch.cuda.get_device_properties(0).total_memory)

        def owned_inventory():
            inventory = {}
            for name, loaded in list(sys.modules.items()):
                file = getattr(loaded, '__file__', None)
                if file is None:
                    continue
                path = Path(file).resolve()
                if not path.is_relative_to(ROOT / 'benchmarks') or path.is_relative_to(ROOT / 'benchmarks/.venv') or path.suffix != '.py':
                    continue
                digest = sha(path)
                require(plan['source_sha256'].get(str(path)) == digest, 'Unpinned loaded project source: ' + str(path))
                inventory[name] = dict(path=str(path), sha256=digest)
            return inventory

        result['owned_modules_before_arithmetic'] = owned_inventory()
        n = plan['tokens']

        def tensor(role, key, shape, selection=None):
            with safe_open(plan['inputs'][role]['path'], framework='pt', device='cpu') as archive:
                part = archive.get_slice(key)
                require(part.get_shape() == shape, 'Retained tensor shape differs: ' + key)
                value = part[:] if selection is None else part[selection]
            require(value.dtype == torch.bfloat16, 'Identical represented BF16 operands required')
            return value.contiguous().cuda()

        q = tensor('current_fixture', 'query', [1, 8, n, 512], (0, 0)).reshape(1, 1, n, 512)
        k = tensor('current_fixture', 'shared_key', [n, 512]).reshape(1, 1, n, 512)
        v = tensor('forward_AV', 'B', [n, 512]).reshape(1, 1, n, 512)
        go = tensor('incoming_AV', 'gY', [8, n, 512], 0).reshape(1, n, 1, 512)
        mask = tensor('current_fixture', 'mask', [1, 1, n, n])
        joined_k = tensor('backward_dQ', 'B', [n, 512]).reshape(k.shape)
        require(torch.equal(k.view(torch.int16), joined_k.view(torch.int16)), 'Retained shared-K join differs')
        del joined_k
        require(all(bool(torch.isfinite(x).all()) for x in (q, k, v, go, mask)), 'Nonfinite retained operand')
        reference = {name: np.load(link['path'], mmap_mode='r', allow_pickle=False)
                     for name, link in plan['full_references'].items()}
        require(all(value.shape == (n, 512) and value.dtype == np.float64 for value in reference.values()),
                'Four matching retained reference layouts required')
        functions = dict(current_native=native.attention_forward, candidate=candidate.attention_forward)
        module = SimpleNamespace(num_key_value_groups=1, layer_idx=4)
        leaves = [value.detach().requires_grad_() for value in (q, k, v)]

        def frame(arm):
            y, probability = functions[arm](module, *leaves, mask, dropout=0., scaling=1., softcap=None,
                                             sliding_window=None, output_attentions=False)
            gradients = torch.autograd.grad(y, leaves, grad_outputs=go)
            return y, *gradients

        for arm in ('current_native', 'candidate'):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            persistent = torch.cuda.memory_allocated()
            native._active_calls = []
            saved = []

            def pack(value):
                saved.append(dict(shape=list(value.shape), dtype=str(value.dtype),
                                  storage_ptr=value.untyped_storage().data_ptr(),
                                  storage_bytes=value.untyped_storage().nbytes(),
                                  actual_mask_storage=value.untyped_storage().data_ptr() == mask.untyped_storage().data_ptr()))
                return value

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
                values = frame(arm)
            torch.cuda.synchronize()
            result['saved_tensor_ledger'][arm] = saved
            result['memory'][arm] = dict(persistent_inputs_bytes=persistent,
                                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                         incremental_peak_bytes=torch.cuda.max_memory_allocated() - persistent,
                                         scope='One-head full FW/VJP; actual complete dense mask and BF16 Q/K/V/gY resident; validation hooks enabled.')
            result['metrics'][arm] = {}
            for name, value in zip(('Y', 'gQ', 'per_head_gK', 'per_head_gV'), values):
                require(value.dtype == torch.bfloat16 and bool(torch.isfinite(value).all()), 'Nonfinite output/local VJP')
                bits = value.detach().reshape(n, 512).cpu().view(torch.uint16).numpy()
                path = output / (arm + '-' + name + '-BF16.npy')
                np.save(path, bits, allow_pickle=False)
                result['retained_arrays'].append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path), role=arm + '.' + name))
                result['metrics'][arm][name] = full_metric(reference[name], bits)
            result.setdefault('call_ledgers', {})[arm] = native._active_calls
            del values, value, bits
            gate()
        result['current_native_reference_pass'] = all(value['coordinate_and_each_row_gates_pass'] for value in result['metrics']['current_native'].values())
        result['candidate_reference_pass'] = all(value['coordinate_and_each_row_gates_pass'] for value in result['metrics']['candidate'].values())
        result['one_head_numerical_screen_pass'] = result['current_native_reference_pass'] and result['candidate_reference_pass']
        # Native reference failures do not waive gates; timing follows the frozen numerical decision.
        if result['one_head_numerical_screen_pass']:
            native._active_calls = None
            for _ in range(2):
                for arm in ('current_native', 'candidate'):
                    values = frame(arm)
                    torch.cuda.synchronize()
                    del values
            for repetition in range(3):
                order = ('current_native', 'candidate') if repetition % 2 == 0 else ('candidate', 'current_native')
                for arm in order:
                    torch.cuda.synchronize()
                    began = time.perf_counter()
                    values = frame(arm)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - began
                    del values
                    result['timings'].append(dict(arm=arm, repetition=repetition, wall_seconds=elapsed,
                                                  scope='Complete one-head FW/VJP including BF16 leaf-gradient allocation; no diagnostic hooks or exports.'))
                    gate()
            result['timing_dispatched'] = True
        final = gate()
        result['owned_modules_at_exit'] = owned_inventory()
        require(all(result['owned_modules_at_exit'].get(name) == value
                    for name, value in result['owned_modules_before_arithmetic'].items()), 'Loaded project sources changed during screen')
        result.update(completed=True, source_sha256=plan['source_sha256'], plan_sha256=sha(plan_path), worker_sha256=sha(__file__),
                      physical_GPU=0, UUID=UUID, capability=list(torch.cuda.get_device_capability(0)),
                      CPU_affinity=sorted(os.sched_getaffinity(0)), Torch_git=torch.version.git_version,
                      torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                      inherited_leases=list(leases), baseline_GPU_MiB=base_used, final_GPU_MiB=final['gpus'][0]['memory_mib'],
                      precision_flags_all_false=all(getattr(owner, key) is False for owner, key in flags),
                      represented_scope=plan['represented_scope'])
    except Exception as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        if native is not None:
            native._active_calls = previous_calls
        for (owner, key), value in zip(flags, previous):
            setattr(owner, key, value)
        result['precision_flags_restored'] = bool(flags) and all(getattr(owner, key) == value for (owner, key), value in zip(flags, previous))
        result['active_calls_restored'] = native is not None and native._active_calls is previous_calls
        result['worker_seconds'] = time.monotonic() - started
        result['peak_RSS_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        signal.setitimer(signal.ITIMER_REAL, 0)
        write(output / 'retained-query128-result.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(dispatch_allowed=False, GPU_framework_calls=0)))
        return
    require(args.plan and args.output, 'Explicit plan/output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
