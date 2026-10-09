"""Default-off actual rank1 SFT attention operand capture; no optimizer update."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREP = HERE / 'e2b-attention-bmm-alignment-resume-20261008-capture-preparation-v1.json'
UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / 'benchmarks/gpu_setup')]


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


class CaptureComplete(Exception):
    """The original local backward finished; the optimizer must remain untouched."""


SFT_PATCHES = (
    ('    torch.set_num_threads(4)\n', '    torch.set_num_threads(1)\n'),
    ('    data = json.loads(args.inputs.read_text())\n',
     '    data = json.loads(args.inputs.read_text())\n'
     '    _original_global_batch = data["batches"][0]\n'
     '    data = {**_original_global_batch, "examples": [_original_global_batch["examples"][1]]}\n'),
    ('                    loss = -logprobs.sum() * world / data["global_target_tokens"]\n',
     '                    loss = -logprobs.sum() * 6 / data["global_target_tokens"]\n'),
    ('                losses.append(float(loss.detach()))\n',
     '                losses.append(float(loss.detach()))\n'
     '                _capture_finish(losses[-1], initial_adapter_sha256, data, parameters, policy)\n'
     '                raise _CaptureComplete()\n'),
)


def fork_sft(source):
    for before, after in SFT_PATCHES:
        require(source.count(before) == 1 and after not in source, 'Exact diagnostic SFT seam changed')
        source = source.replace(before, after, 1)
    return source


def inverse_sft(source):
    for before, after in reversed(SFT_PATCHES):
        require(source.count(after) == 1, 'Exact SFT inverse seam changed')
        source = source.replace(after, before, 1)
    return source


def fork_world_guard(source):
    before, after = "os.environ.get('WORLD_SIZE') != '6'", "os.environ.get('WORLD_SIZE') != '1'"
    require(source.count(before) == 1 and after not in source, 'Exact single-GPU diagnostic wrapper seam')
    return source.replace(before, after, 1)


def plan_contract(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and plan['hold_reason'] is None and set(plan) - set(prep) == {'root_source_admission'},
            'Explicit root source admission required')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Protected capture field changed: ' + key)
    require(all(plan['source_sha256'].get(p) == h for p, h in prep['source_sha256'].items()),
            'Prepared source closure omitted or changed')
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and plan['source_sha256'].get(review['path']) == review['sha256'],
            'Pinned root review required')


def graph_bmms(root, boundaries):
    """Stop at this attention's Q/K/V producers; do not visit preceding layers."""
    queue, seen, found = [(root, 0)], set(), []
    while queue:
        node, depth = queue.pop(0)
        if node is None or node in seen or node in boundaries:
            continue
        seen.add(node)
        require(len(seen) <= 128, 'Attention-local graph traversal bound')
        if node.name() == 'BmmBackward0':
            found.append((depth, node))
        queue.extend((child, depth + 1) for child, _ in node.next_functions)
    require(len(found) == 2 and found[0][0] < found[1][0], 'Exactly two ordered global-attention BMM nodes')
    return {'AV': found[0][1], 'QK': found[1][1]}


def install_capture(torch, output, gate):
    from safetensors.torch import save_file
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    original = gemma.eager_attention_forward
    state = {'forward': None, 'backward': None, 'seen': False, 'rows': [], 'hooks': [],
             'incoming': [], 'counts': Counter(), 'archive_bytes': 0, 'armed': False}

    def meta(tensor):
        return dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype),
                    device=str(tensor.device), storage_offset=tensor.storage_offset())

    def save(name, tensors, extra):
        values = {}
        metadata = {}
        for key, tensor in tensors.items():
            require(tensor.ndim == 3 and tensor.shape[0] == 8 and tensor.dtype == torch.bfloat16
                    and tensor.is_cuda, 'Actual eight-head BF16 BMM/incoming required')
            value = tensor[0].detach().contiguous().cpu()
            require(bool(torch.isfinite(value).all()), 'Retained actual head contains nonfinite values')
            state['archive_bytes'] += value.numel() * value.element_size()
            require(state['archive_bytes'] <= 2**30 - 2**20, 'One-GiB archive budget')
            values[key] = value
            metadata[key] = {**meta(tensor), 'represented_head': 0,
                             'represented_shape': list(value.shape),
                             'finite_checked': True,
                             'payload_sha256': hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()}
        path = output / (name + '.safetensors')
        save_file(values, str(path))
        require(sum(p.stat().st_size for p in output.glob('*.safetensors')) <= 2**30,
                'Actual archive size exceeds one GiB')
        row = dict(name=name, proof=dict(path=str(path), sha256=sha(path)), tensors=metadata, **extra)
        gate()
        return row

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = function(*args, **kwargs)
            if function != torch.ops.aten.bmm.default:
                return result
            forward, backward = state['forward'], state['backward']
            if forward == 'initial':
                ordinal = state['counts']['forward']
                require(ordinal < 2, 'Original global forward has exactly two BMM operations')
                label = ('QK', 'AV')[ordinal]
                name = 'forward-' + label
                state['counts']['forward'] += 1
            elif forward is not None:
                return result  # Original checkpoint replay remains untouched and unarchived.
            elif backward is not None:
                ordinal = state['counts']['backward-' + backward]
                require(ordinal < 2, 'Original BmmBackward has exactly two contractions')
                name = 'backward-' + backward + '-' + str(ordinal)
                state['counts']['backward-' + backward] += 1
            else:
                return result
            require(len(args) == 2 and isinstance(result, torch.Tensor), 'Original binary BMM contract')
            state['rows'].append(save(name, {'A': args[0], 'B': args[1], 'Y': result},
                dict(original_operator='aten.bmm.default', source_attention_layer=4,
                     route='forward source order' if forward else 'named BmmBackward node pre/post hooks',
                     operation_identity_from_kernel_name=False, original_result_returned=True)))
            return result

    def capture(module, query, key, value, attention_mask, **kwargs):
        if module.layer_idx != 4:
            return original(module, query, key, value, attention_mask, **kwargs)
        require(not module.is_sliding and module.head_dim == 512 and query.shape == (1, 8, 7437, 512),
                'Original first global layer4/head512/7437 fixture')
        first = not state['seen']
        state['seen'] = True
        state['forward'] = 'initial' if first else 'checkpoint_replay'
        try:
            result = original(module, query, key, value, attention_mask, **kwargs)
        finally:
            state['forward'] = None
        if not first:
            return result
        scalar_kwargs = {key: val for key, val in kwargs.items() if val is None or type(val) in (int, float, bool, str)}
        state['entry'] = dict(query=meta(query), key=meta(key), value=meta(value),
                              mask=meta(attention_mask), output=meta(result[0]), scalar_kwargs=scalar_kwargs,
                              layer=module.layer_idx, groups=module.num_key_value_groups)
        boundaries = {x.grad_fn for x in (query, key, value, attention_mask) if x.grad_fn is not None}
        nodes = graph_bmms(result[0].grad_fn, boundaries)
        for label, node in nodes.items():
            def prehook(gradients, _label=label):
                require(state['backward'] is None and len(gradients) == 1 and gradients[0] is not None,
                        'Unambiguous original attention backward node entry')
                state['backward'] = _label
                state['incoming'].append(save('incoming-' + _label, {'gY': gradients[0]},
                    dict(provenance='Actual BmmBackward output gradient from complete local masked SFT loss',
                         node_name='BmmBackward0', source_forward_operator=_label)))
                return None

            def posthook(grad_inputs, grad_outputs, _label=label):
                require(state['backward'] == _label and state['counts']['backward-' + _label] == 2,
                        'Both original local matrix gradients observed')
                state['backward'] = None
                return None

            state['hooks'].extend((node.register_prehook(prehook), node.register_hook(posthook)))
        state['armed'] = True
        return result

    gemma.eager_attention_forward = capture

    def restore():
        gemma.eager_attention_forward = original
        for hook in state['hooks']:
            hook.remove()
        state['hooks'].clear()
        return gemma.eager_attention_forward is original

    return Observe(), state, restore


def run(plan_path, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Capture180s')))
    signal.setitimer(signal.ITIMER_REAL, 180)
    plan = json.loads(plan_path.read_text())
    plan_contract(json.loads(PREP.read_text()), plan)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID and len(os.sched_getaffinity(0)) == 1,
            'One root-leased physical G1 and one CPU required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Frozen capture source changed: ' + path)
    require(not output.exists(), 'Fresh capture output required')
    output.mkdir()
    write(output / 'executed-plan.json', plan)
    from e2b_actor_density_v1 import inherited_leases, LAB, sample
    from e2b_owner_snapshot_v2 import check_owners
    from e2b_compact_sft_resume_20261008 import load
    leases = inherited_leases((1,))
    baseline = sample(LAB)
    require(all(row['type'] == 'G' for row in baseline['gpus'][1]['owners']), 'Foreign G1 compute at entry')
    baseline_used = baseline['gpus'][1]['memory_mib']

    def gate():
        snapshot, _ = check_owners(os.getpid(), (1,), baseline, output,
                                    graphics_exception=plan.get('graphics_session'))
        require(snapshot['gpus'][1]['memory_mib'] - baseline_used <= 30720, 'Actual added GPU cap exceeded')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 16 * 2**30, 'Host cap exceeded')
        require(time.monotonic() - began <= 180, 'Actual capture cost cap exceeded')
        return snapshot

    import torch
    import selective_checkpointing
    import fused_softmax
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    import e2b_sft_critical_path_av_cache_config_resume_20261008 as cache
    torch.set_num_interop_threads(1)
    require(torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0),
            'Pinned Torch and one actual SM120 required')
    torch.cuda.set_per_process_memory_fraction(29 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    selected = json.loads(Path(plan['selected_plan_reference']['path']).read_text())
    require(sha(plan['selected_plan_reference']['path']) == plan['selected_plan_reference']['sha256'],
            'Pinned currently selected source plan')
    selected['uuids'] = [UUID]
    selected_path = output / 'selected-runtime-plan.json'
    write(selected_path, selected)
    previous_env = {key: os.environ.get(key) for key in ('WORLD_SIZE', 'LOCAL_RANK')}
    previous_argv = sys.argv
    os.environ.update(WORLD_SIZE='1', LOCAL_RANK='0')
    original_configure = selective_checkpointing.configure
    original_install = fused_softmax.install
    original_attention = gemma.eager_attention_forward
    patched, delegated, capture, observation, restore = [], Counter(), None, None, None
    completed, stopped, error, local, cache_metadata = False, False, None, None, None

    def configure(text, mode):
        nonlocal cache_metadata
        result = cache.configure(text, mode, selected['cache_source'], selected['source_sha256'][selected['cache_source']])
        cache_metadata = result[1]
        return result

    def install(*args, **kwargs):
        nonlocal observation, capture, restore
        require(observation is None, 'One original fused-softmax installation')
        original_install(*args, **kwargs)
        observation, capture, restore = install_capture(torch, output, gate)

    def finish(loss, initial, data, parameters, policy):
        nonlocal local
        require(initial == plan['initial_adapter_sha256'], 'Original rank1 initial adapters required')
        require(capture and capture['armed'] and dict(capture['counts']) ==
                {'forward': 2, 'backward-AV': 2, 'backward-QK': 2}, 'Complete actual six BMM contractions')
        require(len(capture['rows']) == 6 and len(capture['incoming']) == 2 and capture['backward'] is None,
                'Complete local forward and backward operand archive')
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters)
                and all(p.grad is None for p in policy.parameters() if not p.requires_grad),
                'Actual complete local backward must retain finite adapter gradients and frozen base')
        local = dict(loss=loss, global_target_tokens=data['global_target_tokens'], loss_multiplier_world=6,
                     local_example_source=data['examples'][0]['source'], input_tokens=7437,
                     target_tokens=data['examples'][0]['target_tokens'], initial_adapter_sha256=initial,
                     trainable_tensors=len(parameters), finite_adapter_gradients=len(parameters),
                     optimizer_updates=0, DDP_allreduce=False,
                     VJP_scope='Original local rank1 scaled masked SFT loss before DDP gradient reduction; no full-six update')

    def routed_load(path, name):
        path = str(path)
        delegated[path] += 1
        if path == selected['sft_worker'] or path in (selected['compact_wrapper'], selected['pointer_wrapper']):
            raw = Path(path).read_text()
            source = fork_sft(raw) if path == selected['sft_worker'] else fork_world_guard(raw)
            require(hashlib.sha256(source.encode()).hexdigest() == plan['source_forks'][path], 'Prepared capture fork changed')
            module = ModuleType(name)
            module.__file__ = path
            sys.modules[name] = module
            module.__dict__.update(_capture_finish=finish, _CaptureComplete=CaptureComplete)
            exec(compile(source, path + ':single-rank-capture', 'exec'), module.__dict__)
        else:
            module = load(path, name)
        if path in [selected[key] for key in ('softmax_entry', 'norm_entry', 'composition_entry',
                                            'compact_wrapper', 'pointer_wrapper')]:
            patched.append((module, module.load))
            module.load = routed_load
        return module

    class DeferredObservation:
        def __enter__(self):
            # SFT installs the observer during setup, then enters this context at the forward seam.
            require(observation is not None, 'Original attention must install before observation')
            return observation.__enter__()

        def __exit__(self, *args):
            return observation.__exit__(*args)

    # Enter the dispatch observer immediately before the unchanged forward/backward scope.
    try:
        selective_checkpointing.configure = configure
        fused_softmax.install = install
        wrapper = routed_load(selected['softmax_entry'], '_e2b_bmm_capture_selected_softmax')
        # MatrixArithmetic owns the original warmup observation. Compose its context at the narrow seam.
        import flops
        original_enter, original_exit = flops.MatrixArithmetic.__enter__, flops.MatrixArithmetic.__exit__

        def arithmetic_enter(module):
            result = original_enter(module)
            DeferredObservation().__enter__()
            return result

        def arithmetic_exit(module, *args):
            try:
                DeferredObservation().__exit__(*args)
            finally:
                original_exit(module, *args)
            return False

        flops.MatrixArithmetic.__enter__, flops.MatrixArithmetic.__exit__ = arithmetic_enter, arithmetic_exit
        try:
            sys.argv = [selected['softmax_entry'], '--run', '--plan', str(selected_path),
                        '--softmax-arm', 'forward_interleave', '--output', str(output)]
            try:
                wrapper.main()
            except CaptureComplete:
                stopped = True
            require(stopped and local is not None and delegated[selected['sft_worker']] == 1,
                    'Exactly one original local SFT backward and expected pre-optimizer stop')
            gate()
            completed = True
        finally:
            flops.MatrixArithmetic.__enter__, flops.MatrixArithmetic.__exit__ = original_enter, original_exit
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        if restore:
            restore()
        gemma.eager_attention_forward = original_attention
        selective_checkpointing.configure = original_configure
        fused_softmax.install = original_install
        for module, original in reversed(patched):
            module.load = original
        sys.argv = previous_argv
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        signal.setitimer(signal.ITIMER_REAL, 0)
        witness = dict(schema='e2b_attention_bmm_actual_rank1_capture_v1', completed=completed,
            expected_preoptimizer_stop=stopped, error=error, plan_sha256=sha(plan_path),
            worker_sha256=sha(__file__), inherited_leases=list(leases), physical_GPU=1, UUID=UUID,
            CPU_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
            torch_interop_threads=torch.get_num_interop_threads(), Torch_git=torch.version.git_version,
            capability=list(torch.cuda.get_device_capability(0)),
            baseline_GPU_used_MiB=baseline_used,
            precision_flags=dict(allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            worker_seconds=time.monotonic() - began, original_methods_restored=True,
            delegation_counts=dict(delegated), local_backward=local, selected_cache_metadata=cache_metadata,
            attention_entry=capture.get('entry') if capture else None,
            operations=capture['rows'] if capture else [], incoming_gradients=capture['incoming'] if capture else [],
            archive_bytes=sum(p.stat().st_size for p in output.glob('*.safetensors')),
            exact_full_six_gradient_claim=False, numerical_or_performance_qualification=False,
            controlled_timing=False, automatic_promotion=False)
        write(output / 'capture-result.json', witness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
        return
    require(args.plan and args.output, 'Exact root plan and fresh output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
