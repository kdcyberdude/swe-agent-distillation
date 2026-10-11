"""Default-off complete native group VJPs with replicated, stable LoRA inputs.

No framework import or GPU/model access occurs at module load. Root supplies
Torch, the exact native grouped forward, raw transport and admitted parameters.
Only ordinary first-order training (create_graph=False) is supported.
"""
from __future__ import annotations
import ast
from contextlib import contextmanager
import inspect
from types import MethodType

STARTS = tuple(range(0, 60, 4))
TRAINABLE_ELEMENTS = 43827200


def require(ok, message):
    if not ok:
        raise ValueError(message)


def trainable_rows(policy, torch):
    """Snapshot after actual materialization; meta loader may replace objects."""
    rows = []
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad:
            continue
        require(name.startswith('text_model.layers.')
                and name.endswith(('lora_A.weight', 'lora_B.weight'))
                and parameter.device.type == 'cuda' and parameter.dtype == torch.bfloat16
                and not hasattr(parameter, 'to_local') and not parameter.is_meta,
                'Original replicated CUDA BF16 LoRA only; DTensor inputs are rejected')
        layer = int(name.split('.')[2])
        require(layer in range(60), 'Original trainable layer')
        rows.append((name, parameter, layer))
    require(len(rows) == 220 and len({id(p) for _, p, _ in rows}) == 220
            and sum(p.numel() for _, p, _ in rows) == TRAINABLE_ELEMENTS,
            'Exact220 original trainable tensors/43,827,200 elements')
    return tuple(rows)


def ignored_init(original_init, fully_shard, *, enabled=False):
    """One import seam in a fresh original loader; public ignored_params only.

    Original checkpoint reading, initialization seed, state assignment and
    materialization remain its code. Root calls this only after removing the410
    dense base keys with the original meta raw owner. No old live policy changes.
    """
    require(enabled is True, 'Default-off fresh replicated-LoRA FSDP construction')
    source = inspect.getsource(original_init)
    tree = ast.parse(source)
    function = tree.body[0]
    require(isinstance(function, ast.FunctionDef), 'Original loader function source')
    imports = [node for node in function.body if isinstance(node, ast.ImportFrom)
               and node.module == 'torch.distributed.fsdp'
               and [(a.name, a.asname) for a in node.names] == [('fully_shard', None)]]
    require(len(imports) == 1, 'One exact original public fully_shard import seam')
    seam = imports[0]; index = function.body.index(seam)
    function.body.remove(seam)

    def keep_lora(module, *args, **kwargs):
        named = tuple(module.named_parameters())
        selected = tuple((n, p) for n, p in named if p.requires_grad)
        require(all(n.endswith(('lora_A.weight', 'lora_B.weight')) for n, _ in selected),
                'Only original q/v LoRA may remain replicated')
        kwargs['ignored_params'] = set(kwargs.get('ignored_params', ())) | {p for _, p in selected}
        result = fully_shard(module, *args, **kwargs)
        after = {n: p for n, p in module.named_parameters()}
        require(all(after[n] is p for n, p in selected), 'Public FSDP ignored LoRA object identity')
        return result

    namespace = dict(original_init.__globals__, fully_shard=keep_lora)
    exec(compile(ast.fix_missing_locations(tree), original_init.__code__.co_filename + ':GRPO ignored LoRA', 'exec'), namespace)
    bound = namespace[original_init.__name__]
    # Restore the single source seam and prove the original complete AST.
    function.body.insert(index, seam)
    require(ast.dump(tree, include_attributes=False) == ast.dump(ast.parse(source), include_attributes=False),
            'Exact loader inverse after one import seam')
    return bound


def new_pass(cursor_module, transport, gate, *, enabled=False):
    """Fresh full60 cursor per actual segment; keep canonical GPU storage/gate.

    The gate keeps its monotonic single-use serial across passes. Existing raw
    slots may be reused only after the prior pass completed and retired them.
    No existing group cursor or failed runtime is converted or resumed here.
    """
    require(enabled is True and not transport.failed and not transport.rows
            and transport.replacement is None and transport.owner.active
            and set(transport.canonical) == set(range(60))
            and all(slot['state'] == 'RETIRED' for slot in transport.buffers),
            'Default-off quiescent original all60 GPU transport')
    return cursor_module.GroupWeights(transport, gate, enabled=True)


def checkpoint_function(torch, weights, policy, *, starts=STARTS, enabled=False):
    """Bind as _sft32k_checkpoint in the pinned native grouped forward.

    Caller installs the existing enter_layer wrappers and transport.binding
    around the entire forward/backward. Every backward completes autograd.grad
    for all four native layers before draining/retiring its raw window.
    """
    require(enabled is True and starts in (STARTS, (56,)) and weights.cursor.windows ==
            tuple(('forward', g) for g in starts) + tuple(('backward', g) for g in reversed(starts)),
            'Default-off actual all60 or exact last4 visitation schedule')
    snapshot = trainable_rows(policy, torch)
    by_start = {s: tuple((n, p) for n, p, layer in snapshot if s <= layer < s + 4) for s in starts}
    used = {}

    def stable():
        current = trainable_rows(policy, torch)
        require(len(current) == len(snapshot) and all(n == old_n and p is old_p and layer == old_layer
                for (n, p, layer), (old_n, old_p, old_layer) in zip(current, snapshot)),
                'Exactly220 stable parameter IDs/names/order after setup')

    class NativeGroup(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, start, run_group, *parameters):
            stable()
            require(start in starts and start not in used and callable(run_group)
                    and hidden.device.type == 'cuda' and hidden.dtype == torch.bfloat16
                    and hidden.ndim == 3 and hidden.shape[0] == 1 and hidden.shape[2] == 5376
                    and 1 < hidden.shape[1] <= 32768,
                    'One complete native group per actual1xT<=32768x5376 pass')
            expected = by_start[start]
            require(len(parameters) == len(expected) and all(p is q for p, (_, q) in zip(parameters, expected)),
                    'Function inputs use exact original group parameter order')
            ctx.start, ctx.run_group, ctx.parameters = start, run_group, tuple(parameters)
            ctx.versions = tuple(p._version for p in parameters)
            ctx.save_for_backward(hidden)  # Only one GPU boundary per four layers.
            used[start] = True
            try:
                weights.begin('forward', start)
                output = run_group(hidden, start)  # Function.forward already runs without grad.
                require(output.device == hidden.device and output.dtype == hidden.dtype
                        and tuple(output.shape) == tuple(hidden.shape), 'Exact native group output')
                stable(); weights.retire()
                return output
            except BaseException as error:
                weights.failed = weights.cursor.failed = True
                weights.backend.retain_after_failure(error)
                raise

        @staticmethod
        def backward(ctx, incoming):
            try:
                require(torch.is_grad_enabled() is False, 'Only create_graph=False first-order GRPO')
                stable()
                require(tuple(p._version for p in ctx.parameters) == ctx.versions,
                        'Original LoRA state unchanged until complete-group optimizer step')
                hidden, = ctx.saved_tensors
                require(hidden.device.type == 'cuda' and incoming.device == hidden.device
                        and incoming.dtype == hidden.dtype and tuple(incoming.shape) == tuple(hidden.shape),
                        'Resident native saved boundary and incoming gradient')
                weights.begin('backward', ctx.start)
                with torch.enable_grad():
                    replay_input = hidden.detach().requires_grad_(ctx.needs_input_grad[0])
                    with weights.recompute():
                        replay_output = ctx.run_group(replay_input, ctx.start)
                    stable()
                    targets = ((replay_input,) if ctx.needs_input_grad[0] else ()) + ctx.parameters
                    gradients = torch.autograd.grad(replay_output, targets, grad_outputs=incoming,
                        retain_graph=False, create_graph=False, allow_unused=True)
                offset = int(ctx.needs_input_grad[0])
                dx = gradients[0] if offset else None
                dp = gradients[offset:]
                require(len(dp) == len(ctx.parameters) and (dx is not None or not offset),
                        'Complete native input VJP and every ordered parameter slot')
                for gradient, parameter in zip(dp, ctx.parameters):
                    require(gradient is None or (gradient.device == parameter.device
                            and gradient.dtype == parameter.dtype and tuple(gradient.shape) == tuple(parameter.shape)),
                            'Original parameter gradient geometry/dtype/device')
                # None is preserved for conditionally unused parameters. The
                # fixed-order reducer fans in zeros from that rank, and skips
                # globally unused optimizer tensors only after a collective flag.
                weights.backward_complete(); weights.retire()
                return (dx, None, None, *dp)
            except BaseException as error:
                weights.failed = weights.cursor.failed = True
                weights.backend.retain_after_failure(error)
                raise

    def checkpoint(run_group, hidden, start, *, use_reentrant, early_stop):
        require(use_reentrant is False and early_stop is False, 'Exact pinned group checkpoint seam')
        stable()
        if not torch.is_grad_enabled():
            weights.begin('forward', start)
            try:
                output = run_group(hidden, start)
                stable(); weights.retire()
                return output
            except BaseException as error:
                weights.failed = weights.cursor.failed = True
                weights.backend.retain_after_failure(error)
                raise
        return NativeGroup.apply(hidden, start, run_group, *(p for _, p in by_start[start]))

    def complete(*, backward):
        stable()
        expected = len(starts) * (2 if backward else 1)
        require(weights.cursor.index == expected and weights.cursor.window is None
                and not weights.rows and not weights.failed,
                'All actual groups drained and retired before successful completion')
        return dict(full60=starts == STARTS, groups=len(starts), windows=expected, create_graph=False,
                    stable_trainable_tensors=len(snapshot), useful_extra_replay_FLOPs=0,
                    native_runtime_qualified=False)

    checkpoint.complete = complete
    checkpoint.function = NativeGroup
    checkpoint.parameter_rows = snapshot
    return checkpoint


def bind_grouped_forward(original_grouped_forward, checkpoint, *, enabled=False):
    """One guard seam permits the original eval/no-grad all-action audit."""
    require(enabled is True, 'Default-off native grouped forward binding')
    source = inspect.getsource(original_grouped_forward)
    tree = ast.parse(source)
    guards = [n for n in ast.walk(tree) if isinstance(n, ast.If)
              and isinstance(n.test, ast.BoolOp)
              and ast.unparse(n.test.values[0]) == 'not self.training'
              and any(isinstance(x, ast.Constant) and
                      x.value == 'Exact native60 training/no-cache/no-PLE/no-cross-layer-KV contract'
                      for x in ast.walk(n))]
    require(len(guards) == 1, 'One exact native group training guard')
    guard = guards[0]; original = guard.test.values[0]
    guard.test.values[0] = ast.parse('not self.training and torch.is_grad_enabled()', mode='eval').body
    namespace = dict(original_grouped_forward.__globals__, _sft32k_checkpoint=checkpoint)
    exec(compile(ast.fix_missing_locations(tree), original_grouped_forward.__code__.co_filename + ':GRPO grouped', 'exec'), namespace)
    bound = namespace[original_grouped_forward.__name__]
    guard.test.values[0] = original
    require(ast.dump(tree, include_attributes=False) == ast.dump(ast.parse(source), include_attributes=False),
            'Whole native grouped forward inverse after one audit guard seam')
    return bound


@contextmanager
def scope(policy, torch, original_grouped_forward, function, transport, weights, *, enabled=False):
    """One native full-policy pass; caller keeps this open through loss.backward.

    On failure the owned methods and raw allocations stay retained for root's
    bounded process teardown. A successful scope restores exact prior methods.
    """
    require(enabled is True and not transport.failed, 'Default-off fresh native full-policy scope')
    checkpoint = checkpoint_function(torch, weights, policy, enabled=True)
    model = policy.text_model
    forward = bind_grouped_forward(original_grouped_forward, checkpoint, enabled=True)
    restores = []; backward = torch.is_grad_enabled()
    try:
        had, old = 'forward' in model.__dict__, model.__dict__.get('forward')
        replacement = MethodType(forward, model)
        restores.append((model, had, old, replacement)); model.forward = replacement
        for index, layer in enumerate(model.layers):
            had, old, original = 'forward' in layer.__dict__, layer.__dict__.get('forward'), layer.forward
            def layer_forward(_layer, *args, _index=index, _original=original, **kwargs):
                weights.enter_layer(_index)
                return _original(*args, **kwargs)
            replacement = MethodType(layer_forward, layer)
            restores.append((layer, had, old, replacement)); layer.forward = replacement
        with transport.binding(function, weights):
            yield checkpoint
            checkpoint.complete(backward=backward)
    except BaseException as error:
        weights.failed = weights.cursor.failed = True
        transport.retain_after_failure(error)
        raise
    finally:
        if not transport.failed:
            for module, had, old, replacement in reversed(restores):
                require(module.__dict__.get('forward') is replacement, 'Exact owned native method restoration')
                if had: module.forward = old
                else: del module.forward


def mean_allreduce(torch, dist, policy, *, enabled=False):
    """One common full gradient bucket and a common220-entry presence fan-in.

    Every rank participates for every parameter, even with None locally. The
    original loss is scaled by6 before backward, so average(sum6*local loss
    gradients) is the exact real-arithmetic gradient of the original weighted
    K6 sum, even with unequal local calls/denominators. No local averaging occurs.
    BF16 NCCL reduction order still requires native numerical qualification.
    """
    require(enabled is True and dist.get_world_size() == 6, 'Default-off original six-rank mean')
    rows = trainable_rows(policy, torch)
    device = rows[0][1].device
    flags = torch.tensor([int(p.grad is not None) for _, p, _ in rows], dtype=torch.int32, device=device)
    bucket = torch.empty(TRAINABLE_ELEMENTS, dtype=torch.bfloat16, device=device)
    offset = 0
    for _, parameter, _ in rows:
        slot = bucket.narrow(0, offset, parameter.numel()).view(parameter.shape)
        gradient = parameter.grad
        require(gradient is None or (gradient.dtype == parameter.dtype and gradient.device == device
                and tuple(gradient.shape) == tuple(parameter.shape)), 'Original rank-local gradient contract')
        slot.zero_() if gradient is None else slot.copy_(gradient)
        offset += parameter.numel()
    dist.all_reduce(flags, op=dist.ReduceOp.SUM)
    # Installed FSDP uses NCCL AVG for BF16 at world6. Keep its native division
    # scope instead of adding a separate BF16 sum-then-divide rounding step.
    dist.all_reduce(bucket, op=dist.ReduceOp.AVG)
    offset = 0; present = flags.tolist()  # Only220 small integer metadata values.
    for active, (_, parameter, _) in zip(present, rows):
        slot = bucket.narrow(0, offset, parameter.numel()).view(parameter.shape)
        parameter.grad = slot.clone() if active else None
        offset += parameter.numel()
    return dict(gradient_allreduces=1, presence_allreduces=1, parameters=220,
                globally_unused=sum(int(x == 0) for x in present), world_size=6,
                loss_world_size_scale=6, gradient_divisor=6, per_rank_call_average=False)


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"full60_runtime_qualified":false}')
