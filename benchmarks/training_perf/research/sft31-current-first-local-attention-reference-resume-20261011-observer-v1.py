"""Default-off capture of actual Adam1 replay attention and its same-QKV VJP."""
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path

MAX_CLONE_BYTES = 319881216
ARTIFACT_CAP = 384 * 2**20
LAYERS = (0, 1)
COMPONENTS = ('Q', 'K', 'V', 'Y', 'gO', 'gQ', 'gK', 'gV')


def require(value, message):
    if not value:
        raise ValueError(message)


def phase_source(source):
    changes = (
        ('with storage, torch.profiler.record_function("SFT/forward"):',
         'with storage, torch.profiler.record_function("SFT/forward"), _numerical_capture.phase("forward"):'),
        ('with torch.profiler.record_function("SFT/backward"):',
         'with torch.profiler.record_function("SFT/backward"), _numerical_capture.phase("backward"):'))
    changed = source
    for before, after in changes:
        require(changed.count(before) == 1 and after not in changed, 'One original phase seam')
        changed = changed.replace(before, after)
    inverse = changed
    for before, after in reversed(changes):
        inverse = inverse.replace(after, before)
    require(inverse == source, 'All original tensor statements unchanged')
    return changed


class Capture:
    def __init__(self, arm, plan, output, example):
        require(arm in ('control', 'candidate'), 'Declared assignment arm')
        self.arm, self.plan, self.output, self.example = arm, plan, Path(output), example
        self.target = plan['original_corpus']['batches'][0]['per_rank'][4]
        self.selected = example['instance_id'] == self.target['instance_id']
        self.marker_value = self.phase_value = self.context = None
        self.phases, self.events, self.records = [], [], []
        self.values, self.saved, self.completed = {}, {}, set()
        self.bytes, self.exported, self.installed = 0, False, False

    def install(self, policy, runtime):
        import torch
        import torch.distributed as dist
        import gemma_tiled_efficient_training_v8 as native
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as registry
        self.torch, self.dist, self.runtime = torch, dist, runtime
        self.names = [n for n, p in policy.named_parameters() if p.requires_grad]
        require(len(set(self.names)) == len(self.names) == 220, 'Original220 parameter names')
        require(self.selected == (runtime.rank == (4 if self.arm == 'control' else 5)),
                'Exact example4 assignment, not response selection')
        if not self.selected:
            return
        require(self.target['input_tokens'] == self.example['input_tokens'] == 1627
                and self.target['target_tokens'] == self.example['target_tokens'], 'Original example4 lengths')
        if self.arm == 'candidate':
            placement = self.plan['hardware_aware_placement']
            require(self.example['original_example_index'] == 4 and self.example['rank'] == runtime.rank == 5
                    and self.example['batch_index'] == 0 and placement['orders'][0][5] == 4
                    and self.example['policy_sha256'] == placement['policy']['sha256']
                    and self.example['unchanged_global_batch_sha256'] == self.plan['original_corpus']['batches'][0]['sha256'],
                    'Actual selected policy/example/global batch witness')
        else:
            require(self.example == self.target, 'Original unpermuted example4')
        require(policy.config._attn_implementation == native.NAME, 'Actual selected training registry')
        selected = registry[native.NAME]
        centered = inspect.getclosurevars(selected).nonlocals['Centered']
        owner = inspect.getclosurevars(centered.forward).nonlocals['owner']
        require(owner.private.tiled_attention_forward is selected and owner.registry is registry
                and owner.native is native and not owner.closed and owner.active is None,
                'Actual initialized centered/fused Owner closure; no stand-in scope')
        self.bind(owner)

    def bind(self, owner):
        """Separate source-descriptor seam; install() earns actual native Owner identity."""
        require(not self.installed, 'Install once')
        self.owner, self.original = owner, owner.private.tiled_attention_forward
        self.forward, self.vjp = owner.core.forward, owner.core.vjp
        capture = self
        def dispatch(module, *args, **kwargs):
            active = (capture.marker_value is not None and capture.phase_value == 'backward'
                      and owner.step == 1 and getattr(module, 'layer_idx', None) in LAYERS)
            require(capture.context is None, 'No nested registry context')
            if active:
                require(module.sliding_window == 1024 and module.num_key_value_groups == 2
                        and module.is_causal, 'Actual layer0/1 local mask and GQA')
                capture.context = module.layer_idx
            try:
                return capture.original(module, *args, **kwargs)
            finally:
                capture.context = None
        def forward(q, k, v, window):
            result = capture.forward(q, k, v, window)
            layer = capture.context
            if layer is not None:
                require(window == 1024 and layer not in capture.saved, 'One actual replay forward per layer')
                capture.saved[layer] = capture.identity(q, k, v)
                for name, value in zip(('Q', 'K', 'V', 'Y'), (q, k, v, result)):
                    capture.retain(layer, name, value)
            return result
        def vjp(q, k, v, incoming, window):
            identity = capture.identity(q, k, v)
            layers = [n for n, saved in capture.saved.items() if n not in capture.completed and saved == identity]
            active = bool(layers) and capture.phase_value == 'backward' and capture.marker_value is not None
            if active:
                require(len(layers) == 1 and layers[0] not in capture.completed and window == 1024,
                        'One VJP on exact common forward saved storage/strides/versions')
                layer = layers[0]
                capture.retain(layer, 'gO', incoming)
            gradients = capture.vjp(q, k, v, incoming, window)
            if active:
                for name, value in zip(('gQ', 'gK', 'gV'), gradients):
                    capture.retain(layer, name, value)
                capture.completed.add(layer)
            return gradients
        self.dispatch, self.wrapped_forward, self.wrapped_vjp = dispatch, forward, vjp
        owner.core.forward, owner.core.vjp = forward, vjp
        owner.private.tiled_attention_forward = dispatch
        owner.registry.register(owner.native.NAME, dispatch)
        self.installed = True

    @staticmethod
    def identity(*values):
        return tuple((v.data_ptr(), v.storage_offset(), tuple(v.shape), tuple(v.stride()), v._version) for v in values)

    def marker(self, step, batch, digest, initial_sha, targets):
        if step == 0:
            return
        original = self.plan['original_corpus']['batches'][0]
        require(step == 1 and batch == 0 and digest == original['sha256']
                and targets == original['global_target_tokens'] and len(initial_sha) == 64,
                'Original reset Adam1 batch and global normalization')
        value = (step, batch, digest, initial_sha, targets)
        require(self.marker_value in (None, value), 'Idempotent exact marker')
        self.marker_value = value

    @contextmanager
    def phase(self, name):
        require(self.phase_value is None and len(self.phases) < 4
                and name == ('forward', 'backward')[len(self.phases) % 2]
                and (self.marker_value is not None) == (len(self.phases) >= 2), 'Warm/reset/Adam1 phase order')
        self.phase_value = name
        self.phases.append(name)
        try:
            yield
        finally:
            self.phase_value = None

    def retain(self, layer, name, value):
        key = f'layer{layer}.{name}'
        heads = 16 if name in ('K', 'V', 'gK', 'gV') else 32
        shape = [1, 1627, 32, 256] if name in ('Y', 'gO') else [1, heads, 1627, 256]
        require(key not in self.values and list(value.shape) == shape and value.dtype == self.torch.bfloat16
                and value.device == self.runtime.device and not value.is_sparse, 'Actual dense represented BF16 component')
        size = value.numel() * value.element_size()
        require(self.bytes + size <= MAX_CLONE_BYTES, 'Exact two-layer clone envelope before allocation')
        clone = value.detach().clone(memory_format=self.torch.preserve_format)
        require(clone.data_ptr() != value.data_ptr(), 'Isolated diagnostic clone')
        self.values[key] = clone; self.bytes += size
        event = self.torch.cuda.Event(); event.record(self.torch.cuda.current_stream(self.runtime.device))
        self.events.append(event)
        self.records.append(dict(name=key, shape=shape, stride=list(value.stride()), bytes=size,
            dtype='torch.bfloat16', source_data_ptr=value.data_ptr(), clone_data_ptr=clone.data_ptr(),
            source_storage_offset=value.storage_offset(), source_version=value._version,
            phase='Adam1_outer_checkpoint_recomputation' if name in ('Q','K','V','Y') else 'same_saved_QKV_private_VJP'))

    def export(self, parameters, parameter_names, optimizer, output, rank):
        require(self.runtime.done and self.runtime.completed_updates == 1 and self.marker_value is not None
                and self.context is self.phase_value is None and self.phases == ['forward','backward'] * 2
                and rank == self.runtime.rank and parameter_names == self.names and len(parameters) == 220
                and Path(output).resolve() == self.output.resolve() and not self.exported,
                'Original genuine Adam1 terminal export')
        require(all(int(optimizer.state[p]['step'].item()) == 1 for p in parameters), 'All220 Adam1 counters')
        expected = {f'layer{n}.{c}' for n in LAYERS for c in COMPONENTS}
        require((set(self.values) == expected and self.completed == set(LAYERS) and self.bytes == MAX_CLONE_BYTES)
                if self.selected else not self.values and self.bytes == 0, 'Exactly16 selected components or zero')
        self.dist.barrier(); self.torch.cuda.synchronize(self.runtime.device)
        require(all(e.query() for e in self.events), 'Diagnostic copies completed before terminal D2H')
        payload = None
        if self.selected:
            from safetensors.torch import save_file
            target = self.output / f'rank{rank}.attention.safetensors'; temp = target.with_suffix(target.suffix + '.tmp')
            require(not target.exists() and not temp.exists(), 'Create-only snapshot; partial failure retained')
            save_file({n: v.contiguous().cpu() for n, v in self.values.items()}, str(temp))
            require(temp.stat().st_size <= ARTIFACT_CAP, '384MiB snapshot cap')
            digest = hashlib.sha256(temp.read_bytes()).hexdigest(); temp.rename(target)
            payload = dict(path=str(target), bytes=target.stat().st_size, sha256=digest)
        row = dict(schema='sft31_current_first_local_attention_capture_v1', arm=self.arm, rank=rank,
            selected=self.selected, original_example=self.example, target_original_example_index=4,
            original_corpus_batch=self.plan['original_corpus']['batches'][0], marker=list(self.marker_value),
            actual_productive_updates=1, phases=self.phases, tensors=self.records, payload=payload,
            captured_tensor_bytes=self.bytes, window=1024, scale=1.0, dropout=0.0, GQA_groups=2,
            GPU_UUID=self.plan['GPU_UUIDs'][rank],
            selected_forward='centered_BF16_fused_pack', same_forward_saved_QKV_VJP=True,
            lse_scope='Not exposed by selected manual forward; operation reference recomputes FP32 LSE',
            capture_observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            numerical_qualified=False, training_quality_qualified=False, performance_qualified=False,
            producer_payload_hash=True, independent_payload_hash=False, diagnostic_copy_traffic=True)
        raw = (json.dumps(row, indent=2, allow_nan=False) + '\n').encode()
        require(len(raw) <= 2**20, '1MiB metadata cap')
        with (self.output / f'rank{rank}.attention.json').open('xb') as handle: handle.write(raw)
        self.restore(); self.exported = True; self.values.clear(); self.events.clear()

    def restore(self):
        if not self.installed:
            return
        owner = self.owner
        require(owner.core.forward is self.wrapped_forward and owner.core.vjp is self.wrapped_vjp
                and owner.private.tiled_attention_forward is self.dispatch, 'Restore exact owned callbacks')
        current = owner.registry[owner.native.NAME]
        require(current is self.dispatch or (owner.closed and current is owner.original), 'Owner cleanup or own dispatch only')
        owner.core.forward, owner.core.vjp = self.forward, self.vjp
        owner.private.tiled_attention_forward = self.original
        if current is self.dispatch: owner.registry.register(owner.native.NAME, self.original)
        self.installed = False
        # Failed joins/export keep clones and partial files; never release uncertain storage here.


def verify(active, plan, arm, worker):
    """Bounded metadata/stat closure only; independent payload read belongs to screen."""
    selected_rank = 4 if arm == 'control' else 5
    rows = []
    for rank in range(6):
        path = Path(active) / f'rank{rank}.attention.json'
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2**20, 'Bounded rank metadata')
        row = worker.read(path)
        expected = (worker._placement.witness(worker._placement.prior.load_policy(),0,rank)
                    if arm == 'candidate' else plan['original_corpus']['batches'][0]['per_rank'][rank])
        require(row['schema'] == 'sft31_current_first_local_attention_capture_v1' and row['arm'] == arm
                and row['rank'] == rank and row['selected'] == (rank == selected_rank)
                and row['original_example'] == expected and row['GPU_UUID'] == plan['GPU_UUIDs'][rank]
                and row['original_corpus_batch'] == plan['original_corpus']['batches'][0]
                and row['marker'][:3] == [1,0,plan['original_corpus']['batches'][0]['sha256']]
                and len(row['marker']) == 5 and len(row['marker'][3]) == 64
                and row['marker'][4] == plan['original_corpus']['batches'][0]['global_target_tokens']
                and row['actual_productive_updates'] == 1 and row['phases'] == ['forward','backward'] * 2
                and row['same_forward_saved_QKV_VJP'] is True and row['window'] == 1024
                and row['scale'] == 1.0 and row['dropout'] == 0.0 and row['GQA_groups'] == 2
                and row['selected_forward'] == 'centered_BF16_fused_pack'
                and row['capture_observer_source_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                and row['producer_payload_hash'] is True and row['independent_payload_hash'] is False
                and row['diagnostic_copy_traffic'] is True
                and all(row[k] is False for k in ('numerical_qualified','training_quality_qualified','performance_qualified')),
                'Exact current semantic scope and holds')
        if row['selected']:
            require({v['name'] for v in row['tensors']} == {f'layer{n}.{c}' for n in LAYERS for c in COMPONENTS}
                    and len(row['tensors']) == 16 and sum(v['bytes'] for v in row['tensors']) == MAX_CLONE_BYTES
                    and row['captured_tensor_bytes'] == MAX_CLONE_BYTES, 'All16 represented components')
            for value in row['tensors']:
                name=value['name'].split('.')[1]
                shape=([1,1627,32,256] if name in ('Y','gO') else [1,16 if name in ('K','V','gK','gV') else 32,1627,256])
                require(value['shape'] == shape and value['bytes'] == 2*math.prod(shape)
                        and value['dtype'] == 'torch.bfloat16' and value['source_data_ptr'] != value['clone_data_ptr']
                        and value['source_version'] >= 0 and value['source_storage_offset'] >= 0
                        and value['phase'] == ('Adam1_outer_checkpoint_recomputation' if name in ('Q','K','V','Y')
                            else 'same_saved_QKV_private_VJP'), 'Exact component boundary and isolated storage')
            ref = row['payload']; target = Path(active) / f'rank{rank}.attention.safetensors'
            require(ref['path'] == str(target) and target.is_file() and not target.is_symlink()
                    and target.stat().st_size == ref['bytes'] <= ARTIFACT_CAP and len(ref['sha256']) == 64,
                    'Producer snapshot identity without second payload read')
        else:
            require(row['tensors'] == [] and row['payload'] is None and row['captured_tensor_bytes'] == 0, 'No other-rank operands')
        rows.append(row)
    worker.write(Path(active) / 'all-rank-attention-capture-closure.json', dict(passed=True,
        schema='sft31_current_first_local_attention_capture_metadata_closure_v1', arm=arm,
        selected_rank=selected_rank, actual_productive_updates=1, components=16,
        independent_payload_hash=False, numerical_qualified=False, performance_qualified=False))
