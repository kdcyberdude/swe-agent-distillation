"""Default-off timing seams for the two pinned native SFT600 recipes.

Importing this file imports no framework. The caller supplies already-loaded
Torch and one root-owned common 600s interval. No additional synchronization,
tensor view, tensor arithmetic, gradient replacement or module backward hook.
CUDA elapsed times are diagnostic: credit uses host envelopes joined by the
recipe's existing whole-device fences, without CUDA/host clock interpolation.
"""
from contextlib import contextmanager
import ast
import inspect
import time
from types import SimpleNamespace


def require(ok, message):
    if not ok:
        raise ValueError(message)


def private(original, observer, edits, *, globals_override=None):
    """Exact reversible source insertions, in a private function namespace."""
    underlying = inspect.unwrap(original)
    source = inspect.getsource(underlying)
    changed = source
    for old, new, count in edits:
        require(changed.count(old) == count, 'Pinned source seam changed')
        changed = changed.replace(old, new)
    inverse = changed
    for old, new, count in reversed(edits):
        require(inverse.count(new) == count, 'Owned source inverse changed')
        inverse = inverse.replace(new, old)
    require(inverse == source, 'Complete source inverse')
    namespace = dict(underlying.__globals__, _sft600=observer)
    namespace.update(globals_override or {})
    exec(compile(ast.parse(changed), underlying.__code__.co_filename + ':SFT600 observer', 'exec'), namespace)
    result = namespace[original.__name__]
    result.sft600_source_inverse_verified = True
    return result


def attention_split(tokens, config, head_dims):
    require(1 < tokens <= 32768 and len(config.layer_types) == len(head_dims), 'Real native document geometry')
    forward = backward = 0
    for index, (kind, dim) in enumerate(zip(config.layer_types, head_dims)):
        require(kind in ('sliding_attention', 'full_attention') and dim > 0, 'Original attention geometry')
        window = min(tokens, config.sliding_window) if kind == 'sliding_attention' else tokens
        pairs = window * (window + 1) // 2 + max(0, tokens - window) * window
        scalar = config.num_attention_heads * dim * pairs
        forward += 4 * scalar
        backward += (6 if index == 0 else 8) * scalar
    return forward, backward


def large_split(policy, owner, tokens, targets):
    """Split exactly the retained useful-work estimate; requested shapes only."""
    config = policy.text_model.config
    require(config.num_hidden_layers == 60 and config.num_kv_shared_layers == 0
            and 0 < targets < tokens <= 32768 and len(owner.shapes) == 410
            and not policy.text_model.embed_tokens.weight.requires_grad, 'Original large SFT estimate contract')
    work = {start: [0, 0] for start in range(0, 60, 4)}
    for (_path, stem), (outputs, inputs) in owner.shapes.items():
        parts = stem.split('.')
        require(parts[:3] == ['model', 'language_model', 'layers'], 'Original requested raw shape')
        layer = int(parts[3]); require(0 <= layer < 60, 'Original layer')
        value = 2 * tokens * outputs * inputs
        work[layer // 4 * 4][0] += value
        if layer != 0 or parts[-1] not in ('q_proj', 'k_proj', 'v_proj'):
            work[layer // 4 * 4][1] += value
    projections = parameters = 0
    for name, module in policy.named_modules():
        if not hasattr(module, 'lora_A') or not hasattr(module, 'lora_B'):
            continue
        parts = name.split('.')
        require(parts[:2] == ['text_model', 'layers'] and parts[-1] in ('q_proj', 'v_proj'), 'Original q/v LoRA')
        layer = int(parts[2]); a, b = module.lora_A.weight, module.lora_B.weight
        rank, inputs = a.shape; outputs, other_rank = b.shape
        require(rank == other_rank == 32 and a.requires_grad and b.requires_grad, 'Original rank32 LoRA')
        fa, fb = 2 * tokens * inputs * rank, 2 * tokens * rank * outputs
        work[layer // 4 * 4][0] += fa + fb
        work[layer // 4 * 4][1] += fa * (1 if layer == 0 else 2) + 2 * fb
        parameters += a.numel() + b.numel(); projections += 1
    require(projections == 110 and parameters == 43827200, 'Original110 projections/220 LoRA tensors')
    for layer, module in enumerate(policy.text_model.layers):
        local = config.layer_types[layer] == 'sliding_attention'
        window = min(tokens, config.sliding_window) if local else tokens
        pairs = window * (window + 1) // 2 + max(0, tokens - window) * window
        scalar = config.num_attention_heads * module.self_attn.head_dim * pairs
        work[layer // 4 * 4][0] += 4 * scalar
        work[layer // 4 * 4][1] += (6 if layer == 0 else 8) * scalar
    vocab, hidden = policy.lm_head.weight.shape
    require(hidden == 5376 and not policy.lm_head.weight.requires_grad, 'Original frozen head')
    return work, 2 * targets * vocab * hidden


class Observer:
    def __init__(self, torch, *, rank, gpu_UUIDs, common_start_ns, enabled=False,
                 event_cap=1024, record_cap=4096, clock=time.monotonic_ns):
        require(enabled is True, 'Default-off SFT observer')
        require(type(rank) is int and rank in range(6) and len(gpu_UUIDs) == 6
                and len(set(gpu_UUIDs)) == 6 and all(isinstance(x, str) and x for x in gpu_UUIDs)
                and type(common_start_ns) is int and common_start_ns > 0
                and 0 < event_cap <= 1024 and 0 < record_cap <= 4096, 'Root-pinned all6/common600 bounds')
        self.torch, self.rank, self.UUIDs, self.clock = torch, rank, tuple(gpu_UUIDs), clock
        self.common_start_ns, self.common_end_ns = common_start_ns, common_start_ns + 600_000_000_000
        self.event_cap, self.record_cap = event_cap, record_cap
        self.update = 0; self.ordinal = 0; self.pending = []; self.rows = []; self.handles = []
        self.calibrations = []; self.small_active = False; self.small_linear = [0, 0]
        self.small_work = None; self.large_work = None; self.closed = False; self.failed = False
        self.capture_disabled = False; self.gap = None; self.missed_units = 0

    def attach(self, torch):
        require(self.torch is None or self.torch is torch, 'Already-imported original framework identity')
        self.torch = torch

    def validate_rank(self, rank, world, UUIDs):
        require(rank == self.rank and world == 6 and tuple(UUIDs) == self.UUIDs,
                'Actual native rank/all6 UUID mapping equals root observer mapping')

    def small_guard(self, args, rank, world, UUIDs):
        self.validate_rank(rank, world, UUIDs)
        require(args.model == 'e2b' and args.attention == 'sdpa' and args.softmax == 'torch'
                and args.activation_storage == 'gpu' and args.checkpoint_cache == 'none'
                and args.trajectory and args.minimum_training_seconds == 600., 'Current small native SFT recipe only')

    def set_update(self, update):
        require(type(update) is int and update >= 0 and not self.closed, 'Warmup0/positive actual update')
        self.update = update

    def begin(self, unit, phase, useful_flops):
        if self.update == 0:
            return None
        require(not self.closed, 'Observer closed')
        if self.capture_disabled or len(self.pending) >= self.event_cap or len(self.rows) + len(self.pending) >= self.record_cap - 1:
            self.disable_capture('event_or_record_capacity', missing_unit=True)
            return None
        require(useful_flops is None or type(useful_flops) is int and useful_flops >= 0, 'Useful scalar or explicit unknown')
        self.ordinal += 1
        row = dict(record_id=f'{self.rank}:{self.common_start_ns}:{self.ordinal}', rank=self.rank,
            gpu=self.rank, gpu_UUID=self.UUIDs[self.rank], update=self.update, unit=unit, phase=phase,
            useful_flops=useful_flops, start_ns_min=self.clock(), start_ns_max=None,
            end_ns_min=None, end_ns_max=None, completed=False, stream_join_verified=False,
            time_bounds_verified=False, status='awaiting_existing_device_fence')
        first = self.torch.cuda.Event(enable_timing=True); first.record()
        ticket = dict(row=row, first=first, last=None)
        self.pending.append(ticket)
        return ticket

    def disable_capture(self, reason, *, missing_unit=False):
        self.capture_disabled = True; self.missed_units += int(missing_unit)
        if self.gap is None:
            self.ordinal += 1
            self.gap = dict(record_id=f'{self.rank}:{self.common_start_ns}:{self.ordinal}',
                rank=self.rank, gpu=self.rank, gpu_UUID=self.UUIDs[self.rank], update=self.update,
                unit='uncaptured_useful_work', phase='unknown', useful_flops=None,
                start_ns_min=self.clock(), start_ns_max=None, end_ns_min=None, end_ns_max=None,
                completed=False, stream_join_verified=False, time_bounds_verified=False,
                status='capture_disabled_native_work_continues', reason=reason)

    def end(self, ticket):
        if ticket is not None:
            require(ticket['last'] is None, 'One actual unit completion')
            ticket['last'] = self.torch.cuda.Event(enable_timing=True); ticket['last'].record()

    @contextmanager
    def unit(self, name, phase, useful_flops):
        ticket = self.begin(name, phase, useful_flops)
        try:
            yield ticket
        except BaseException:
            if ticket is not None:
                ticket['row']['status'] = 'unit_failed_incomplete'
            raise
        else:
            self.end(ticket)

    def synchronize(self, original):
        """Call exactly one existing device fence, with a bounded event anchor."""
        if self.update == 0:
            return original()
        if len(self.calibrations) >= 128:
            self.disable_capture('calibration_capacity')
        before = self.clock(); anchor = None
        if not self.capture_disabled:
            anchor = self.torch.cuda.Event(enable_timing=True); anchor.record()
        result = original(); after = self.clock()
        if anchor is not None:
            require(anchor.query(), 'Existing whole-device fence completed anchor')
            self.calibrations.append(dict(host_before_ns=before, host_after_ns=after,
                scope='Existing whole-device fence; CUDA/host affine clock conversion unqualified'))
        self.observed_end_ns = after
        if self.gap is not None:
            self.gap.update(start_ns_max=after, end_ns_min=self.gap['start_ns_min'], end_ns_max=after,
                stream_join_verified=True, time_bounds_verified=True)
        waiting = []
        for ticket in self.pending:
            row, last = ticket['row'], ticket['last']
            if last is None:
                waiting.append(ticket); continue
            require(ticket['first'].query() and last.query(), 'Existing device fence completed unit events')
            elapsed = ticket['first'].elapsed_time(last)
            require(elapsed >= 0 and elapsed < float('inf'), 'Finite diagnostic CUDA interval')
            row.update(start_ns_max=after, end_ns_min=row['start_ns_min'], end_ns_max=after,
                completed=True, stream_join_verified=True, time_bounds_verified=True,
                cuda_ms=elapsed, status='complete_outer_device_fence_envelope',
                timing_scope='Host enqueue start through existing whole-device fence; CUDA duration diagnostic only')
            self.rows.append(row)
        self.pending = waiting
        return result

    def install_small(self, torch, policy, phase):
        def count(module, inputs, output):
            if self.small_active and phase() == 'forward':
                x = inputs[0]
                require(x.numel() % module.in_features == 0, 'Original linear requested rows')
                value = 2 * (x.numel() // module.in_features) * module.in_features * module.out_features
                self.small_linear[0] += value
                self.small_linear[1] += value * (int(x.requires_grad) + int(module.weight.requires_grad))
        self.handles.extend(module.register_forward_hook(count) for module in policy.modules()
                            if isinstance(module, torch.nn.Linear))

    @contextmanager
    def small_forward(self, tokens, config, head_dims):
        self.small_linear = [0, 0]; self.small_active = self.update > 0
        with self.unit('small_complete_body_and_original_head', 'forward', None) as ticket:
            try:
                yield
                if ticket is not None:
                    af, ab = attention_split(tokens, config, head_dims)
                    ticket['row']['useful_flops'] = self.small_linear[0] + af
                    self.small_work = self.small_linear[1] + ab
                    ticket['row']['source'] = 'Actual initial-forward Linear input/weight flags plus retained attention estimate'
            finally:
                self.small_active = False

    def small_backward(self):
        require(self.capture_disabled or self.update == 0 or self.small_work is not None, 'Actual initial-forward estimate precedes backward')
        return self.unit('small_complete_loss_backward', 'backward', self.small_work)

    def configure_large(self, policy, owner, tokens, targets, original_report):
        self.large_work, head = large_split(policy, owner, tokens, targets)
        require(sum(sum(x) for x in self.large_work.values()) + 2 * head ==
                original_report['useful_model_training_flops_estimate'], 'Exact retained useful-work total')

    def group(self, start, phase):
        require(self.large_work is not None and start in self.large_work, 'Configured original native group')
        return self.unit(f'large_native_layers_{start}_{start + 3}', phase,
                         0 if phase == 'replay' else self.large_work[start][phase == 'backward'])

    def head_checkpoint(self, checkpoint, function, preceding, targets, head, *, use_reentrant):
        require(use_reentrant is False and not head.weight.requires_grad, 'Original frozen selected-head checkpoint')
        value = 2 * preceding.shape[0] * head.weight.shape[0] * head.weight.shape[1]
        with self.unit('large_original_selected_head_chunk', 'forward', value):
            result = checkpoint(function, preceding, targets, use_reentrant=False)
        if self.update > 0 and not self.capture_disabled and preceding.requires_grad:
            require(result.requires_grad, 'Original head result participates in first-order backward')
            state = {'ticket': None, 'begun': False}
            def incoming(gradient):
                require(not state['begun'], 'One original head incoming VJP')
                state['begun'] = True
                state['ticket'] = self.begin('large_original_selected_head_chunk', 'backward', value)
            def completed(gradient):
                require(state['begun'], 'Original head incoming precedes input VJP')
                self.end(state['ticket'])
            self.handles.extend((result.register_hook(incoming), preceding.register_hook(completed)))
        return result

    def close(self, *, failed=False):
        for handle in self.handles:
            handle.remove()
        self.handles.clear(); self.closed = True; self.failed = self.failed or failed

    def receipt(self):
        records = sorted(self.rows + [x['row'] for x in self.pending] + ([self.gap] if self.gap else []),
                         key=lambda row: int(row['record_id'].rsplit(':', 1)[1]))
        return dict(schema='baseline32k_SFT600_useful_events_v1', default_off=True,
            common_start_ns=self.common_start_ns, common_end_ns=self.common_end_ns, gpu_UUIDs=list(self.UUIDs),
            rank=self.rank, records=records, calibrations=self.calibrations,
            observed_end_ns=getattr(self, 'observed_end_ns', None),
            capture_complete=bool(self.rows) and not self.pending and self.closed and not self.failed
                and not self.capture_disabled and getattr(self, 'observed_end_ns', 0) >= self.common_end_ns,
            capture_disabled=self.capture_disabled, missed_units=self.missed_units,
            run_failed=self.failed, window_reader='baseline32k-inference600-observer-v1.py:MinuteFlops',
            reader_mapping='add_work(row with host_begin=start_ns_min/1e9,host_completed=end_ns_max/1e9,useful_flops)',
            extra_replay_useful_flops=0, fine_grained_small_shared_KV_VJP_timing='unknown',
            numerical_qualified=False, performance_overhead_qualified=False, ten_minute_target_qualified=False)

    def add_to_reader(self, reader):
        require(reader.t0 == self.common_start_ns / 1e9 and reader.active == set(range(6)),
                'Shared exact600 interval and full6 allocation reader')
        for row in self.receipt()['records']:
            mapped = dict(row, host_begin=row['start_ns_min'] / 1e9,
                          host_completed=None if row['end_ns_max'] is None else row['end_ns_max'] / 1e9)
            reader.add_work(mapped, useful_flops=row['useful_flops'])


def _close_after(function, observer):
    def bound(*args, **kwargs):
        try:
            result = function(*args, **kwargs)
        except BaseException:
            observer.close(failed=True)
            raise
        else:
            observer.close()
            return result
    bound.sft600_source_inverse_verified = function.sft600_source_inverse_verified
    return bound


def bind_small_main(original, observer, *, enabled=False):
    require(enabled is True, 'Default-off private small native loop')
    edits = [
        ('    import torch\n', '    import torch\n    _sft600.attach(torch)\n', 1),
        ('    torch.set_num_threads(4)\n', '    _sft600.small_guard(args, rank, world, uuids)\n    torch.set_num_threads(4)\n', 1),
        ('    for repetition in range(args.repeats + 1):\n', '    for repetition in range(args.repeats + 1):\n        _sft600.set_update(repetition)\n', 1),
        ('             if isinstance(m, torch.nn.Linear)] if args.model == "e2b" or varying else []\n',
         '             if isinstance(m, torch.nn.Linear)] if args.model == "e2b" or varying else []\n    _sft600.install_small(torch, policy, lambda: arithmetic.phase)\n', 1),
        ('with storage, torch.profiler.record_function("SFT/forward"):',
         'with storage, torch.profiler.record_function("SFT/forward"), _sft600.small_forward(len(ids), config, [layer.self_attn.head_dim for layer in text.layers]):', 1),
        ('with torch.profiler.record_function("SFT/backward"):',
         'with torch.profiler.record_function("SFT/backward"), _sft600.small_backward():', 1),
    ]
    count = inspect.getsource(original).count('torch.cuda.synchronize()')
    require(count > 0, 'Original natural synchronization fences')
    edits.append(('torch.cuda.synchronize()', '_sft600.synchronize(torch.cuda.synchronize)', count))
    return _close_after(private(original, observer, edits), observer)


def bind_large_scheduler(original, observer, *, enabled=False):
    require(enabled is True, 'Default-off private native-group scheduler')
    edits = [
        ('                output = run_group(hidden, start)  # Function.forward already runs without grad.\n',
         "                with _sft600.group(start, 'forward'):\n                    output = run_group(hidden, start)  # Function.forward already runs without grad.\n", 1),
        ('                        replay_output = ctx.run_group(replay_input, ctx.start)\n',
         "                        with _sft600.group(ctx.start, 'replay'):\n                            replay_output = ctx.run_group(replay_input, ctx.start)\n", 1),
        ('                    gradients = torch.autograd.grad(replay_output, targets, grad_outputs=incoming,\n                        retain_graph=False, create_graph=False, allow_unused=True)\n',
         "                    with _sft600.group(ctx.start, 'backward'):\n                        gradients = torch.autograd.grad(replay_output, targets, grad_outputs=incoming,\n                            retain_graph=False, create_graph=False, allow_unused=True)\n", 1),
        ('                output = run_group(hidden, start)\n',
         "                with _sft600.group(start, 'forward'):\n                    output = run_group(hidden, start)\n", 1),
    ]
    checkpoint = private(original.checkpoint_function, observer, edits)
    scope = private(original.scope, observer, [], globals_override={'checkpoint_function': checkpoint})
    return SimpleNamespace(**dict(vars(original), checkpoint_function=checkpoint, scope=scope))


def bind_large_run(original, observer, *, enabled=False):
    require(enabled is True, 'Default-off private large native loop')
    edits = [
        ("    rank = int(os.environ['LOCAL_RANK'])\n", "    rank = int(os.environ['LOCAL_RANK'])\n    _sft600.validate_rank(rank, int(os.environ['WORLD_SIZE']), plan['GPU_UUIDs'])\n", 1),
        ('        import torch\n', '        import torch\n        _sft600.attach(torch)\n', 1),
        ("        scheduler = load(HERE / (PREFIX + 'fullmodel-v1.py'), 'grpo_native_group_autograd')\n",
         "        scheduler = load(HERE / (PREFIX + 'fullmodel-v1.py'), 'grpo_native_group_autograd')\n        scheduler = bind_large_scheduler(scheduler, _sft600, enabled=True)\n", 1),
        ('        import resum_training as resum\n',
         '        import resum_training as resum\n        resum = SimpleNamespace(**dict(vars(resum), selected_logprobs=private(resum.selected_logprobs, _sft600, [("results.append(checkpoint(one_chunk, preceding, targets, use_reentrant=False))", "results.append(_sft600.head_checkpoint(checkpoint, one_chunk, preceding, targets, head, use_reentrant=False))", 1)])))\n', 1),
        ("        useful = load(HERE/'baseline32k-large-useful-work-v1.py', 'large_useful_matrix_work').report(policy,state.owner,len(ids),len(target_positions))\n",
         "        useful = load(HERE/'baseline32k-large-useful-work-v1.py', 'large_useful_matrix_work').report(policy,state.owner,len(ids),len(target_positions))\n        _sft600.configure_large(policy, state.owner, len(ids), len(target_positions), useful)\n", 1),
        ('            for repetition in range(1000):\n', '            for repetition in range(1000):\n                _sft600.set_update(repetition)\n', 1),
    ]
    count = inspect.getsource(original).count('torch.cuda.synchronize()')
    require(count > 0, 'Original natural synchronization fences')
    edits.append(('torch.cuda.synchronize()', '_sft600.synchronize(torch.cuda.synchronize)', count))
    return _close_after(private(original, observer, edits, globals_override={
        'bind_large_scheduler': bind_large_scheduler, 'SimpleNamespace': SimpleNamespace, 'private': private}), observer)


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"qualification":false}')
