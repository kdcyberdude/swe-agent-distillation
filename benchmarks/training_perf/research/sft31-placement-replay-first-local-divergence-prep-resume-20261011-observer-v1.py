"""Default-off provider: original example4, layer0/1 q/v represented operands only."""
from contextlib import contextmanager
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import textwrap

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
QV = ROOT/'grpo_workstation_lab/adapters/qat_recomputed_qv_norm_policy_v1.py'
LORA = ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py'
LORA_SHA = '5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92'
MAX_CLONE_BYTES = 279289856
ARTIFACT_CAP = 384 * 2**20
TARGETS = {f'text_model.layers.{layer}.self_attn.{role}': (8192 if role == 'q_proj' else 4096)
           for layer in (0, 1) for role in ('q_proj', 'v_proj')}

def require(value, message):
    if not value:
        raise ValueError(message)

def forward_source(source):
    before = '    for part in inputs.split(TOKEN_CHUNK, dim=-2):'
    require(source.count(before) == 1 and '_first_local' not in source,
            'One exact original q/v chunk loop')
    start = source.index(before)
    end = source.index('    return pieces[0]', start)
    old = source[start:end]
    lines = old.splitlines(keepends=True)
    changed = ('    for _first_ordinal, part in enumerate(inputs.split(TOKEN_CHUNK, dim=-2)):\n'
               '        with _first_local.chunk(self, _first_ordinal, part):\n'
               + ''.join('    ' + line for line in lines[1:]))
    result = source[:start] + changed + source[end:]
    require(result.replace(changed, old, 1) == source,
            'Whole forward inverse: native checkpoint/LoRA calls and order unchanged')
    return result

def phase_source(source):
    changes = (
        ('with storage, torch.profiler.record_function("SFT/forward"):',
         'with storage, torch.profiler.record_function("SFT/forward"), _numerical_capture.phase("forward"):'),
        ('with torch.profiler.record_function("SFT/backward"):',
         'with torch.profiler.record_function("SFT/backward"), _numerical_capture.phase("backward"):'))
    changed = source
    for before, after in changes:
        require(changed.count(before) == 1 and after not in changed, 'Exact original tensor phase context')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(changes):
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, 'Whole tensor phase inverse; all arithmetic and transfers preserved')
    return changed

class Capture:
    def __init__(self, arm, plan, output, example):
        require(arm in ('control', 'candidate'), 'One declared original arm')
        self.arm, self.plan, self.output, self.example = arm, plan, Path(output), example
        target = plan['original_corpus']['batches'][0]['per_rank'][4]
        self.target = target
        self.selected = example['instance_id'] == target['instance_id']
        self.values, self.records, self.events, self.handles = {}, [], [], []
        self.bytes = 0
        self.marker_value = self.context = None
        self.phase_value, self.phases = None, []
        self.hook_keys = set()
        self.modules, self.module_names, self.chunks = {}, {}, {}
        self.forward_class = self.original_forward = self.installed_forward = None
        self.exported = False

    def install(self, policy, runtime):
        import torch
        import torch.distributed as dist
        self.torch, self.dist, self.runtime = torch, dist, runtime
        self.names = [name for name, value in policy.named_parameters() if value.requires_grad]
        require(len(self.names) == len(set(self.names)) == 220,
                'Original220 trainable parameter names; no all-gradient recapture')
        require(self.selected == (runtime.rank == (4 if self.arm == 'control' else 5)),
                'Exact original example4 rank under each frozen assignment')
        if not self.selected:
            return
        require(all(self.example[key] == self.target[key]
                    for key in ('instance_id', 'repo', 'input_tokens', 'target_tokens'))
                and self.target['input_tokens'] == 1627,
                'Exact represented original example4 identity and length')
        self.modules = {name: module for name, module in policy.named_modules() if name in TARGETS}
        require(set(self.modules) == set(TARGETS) and len({id(m) for m in self.modules.values()}) == 4,
                'Four actual layer0/1 q/v modules, no aliases')
        classes = {type(module) for module in self.modules.values()}
        require(len(classes) == 1, 'One original RecomputedLoRA class')
        cls = next(iter(classes))
        original = cls.forward
        source = textwrap.dedent(inspect.getsource(original))
        qv_raw = QV.read_bytes()
        qv_class = next(n for n in ast.parse(qv_raw.decode()).body
                        if isinstance(n, ast.ClassDef) and n.name == 'RecomputedLoRA')
        qv_forward = next(n for n in qv_class.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
        require(Path(inspect.getsourcefile(original)).resolve() == QV
                and source.strip() == textwrap.dedent('\n'.join(qv_raw.decode().splitlines()
                    [qv_forward.lineno-1:qv_forward.end_lineno])).strip()
                and hashlib.sha256(qv_raw).hexdigest() == self.plan['numerical_capture']['contract']['qv_source_sha256']
                and hashlib.sha256(LORA.read_bytes()).hexdigest() == LORA_SHA,
                'Exact original q/v and BF16 native arithmetic source')
        for name, module in self.modules.items():
            native = inspect.unwrap(module._original_forward)
            require(Path(inspect.getsourcefile(native)).resolve() == LORA
                    and native.__name__ == 'bf16_lora_forward'
                    and list(module.lora_A.weight.shape) == [32, 5376]
                    and list(module.lora_B.weight.shape) == [TARGETS[name], 32],
                    'Actual native forward origin and represented A/B shape')
            self.module_names[id(module)] = name
            self.chunks[name] = []
            self.handles.append(module.lora_A.register_forward_hook(self._forward_hook(name, 'Z')))
            self.handles.append(module.base_layer.register_forward_hook(self._forward_hook(name, 'base_output')))
            self.handles.append(module.lora_B.register_forward_hook(self._gradient_hook(name)))
        scope = {**original.__globals__, '_first_local': self}
        exec(compile(forward_source(source), str(QV) + ':diagnostic_chunk_context_inverse', 'exec'), scope)
        self.forward_class, self.original_forward = cls, original
        self.installed_forward = scope['forward']
        require(cls.forward is original, 'Own exact private forward binding')
        cls.forward = self.installed_forward

    def marker(self, step, batch, digest, initial_sha, targets):
        if step == 0:
            return
        expected = self.plan['original_corpus']['batches'][0]
        require(step == 1 and batch == 0 and digest == expected['sha256']
                and targets == expected['global_target_tokens'] and len(initial_sha) == 64,
                'Original reset Adam1 batch/normalization/shard marker')
        value = (step, batch, digest, initial_sha, targets)
        require(self.marker_value in (None, value), 'Exact idempotent source marker')
        self.marker_value = value

    @contextmanager
    def phase(self, name):
        require(self.phase_value is None and len(self.phases) < 4
                and name == ('forward', 'backward')[len(self.phases) % 2]
                and (self.marker_value is not None) == (len(self.phases) >= 2),
                'Original warm forward/backward then reset Adam1 forward/backward')
        self.phase_value = name
        self.phases.append(name)
        try:
            yield
        finally:
            self.phase_value = None

    @contextmanager
    def chunk(self, module, ordinal, inputs):
        name = self.module_names.get(id(module))
        active = (self.selected and self.marker_value is not None and name is not None
                  and self.phase_value == 'forward')
        if not active:
            yield
            return
        require(self.context is None and self.runtime.completed_updates == 0 and not self.runtime.done
                and ordinal == len(self.chunks[name]) and ordinal in (0, 1)
                and list(inputs.shape) == [1, 1024 if ordinal == 0 else 603, 5376],
                'Original first-forward chunk ordinal/shape; duplicates/replays inside context rejected')
        self.context = (name, ordinal)
        self.chunks[name].append(ordinal)
        try:
            self.retain(name, ordinal, 'X', inputs)
            if ordinal == 0:
                self.retain(name, None, 'A', module.lora_A.weight)
                self.retain(name, None, 'B', module.lora_B.weight)
            yield
            require(all(self.key(name, ordinal, kind) in self.values for kind in ('X', 'Z', 'base_output'))
                    and self.key(name, ordinal, 'G_B_hook') in self.hook_keys,
                    'Every original first-forward component and gradient witness')
        finally:
            self.context = None

    @staticmethod
    def key(name, ordinal, kind):
        return name + '.' + ('weight' if ordinal is None else f'chunk{ordinal}') + '.' + kind

    def retain(self, name, ordinal, kind, value):
        key = self.key(name, ordinal, kind)
        require(key not in self.values and value.dtype == self.torch.bfloat16
                and value.device == self.runtime.device and not value.is_sparse,
                'One dense BF16 component on original CUDA device')
        expected = ([32, 5376] if kind == 'A' else [TARGETS[name], 32] if kind == 'B'
                    else [1, 1024 if ordinal == 0 else 603, 5376 if kind == 'X' else 32 if kind == 'Z' else TARGETS[name]])
        require(list(value.shape) == expected, 'Actual represented source component shape')
        size = value.numel() * value.element_size()
        require(self.bytes + size <= MAX_CLONE_BYTES, 'Predeclared279289856-byte GPU clone envelope')
        clone = value.detach().clone(memory_format=self.torch.preserve_format)
        require(clone.data_ptr() != value.data_ptr() and clone.shape == value.shape
                and clone.dtype == value.dtype and clone.device == value.device,
                'Detached isolated represented clone; original storage unchanged')
        self.values[key] = clone
        self.bytes += size
        event = self.torch.cuda.Event()
        event.record(self.torch.cuda.current_stream(self.runtime.device))
        self.events.append(event)
        self.records.append(dict(name=key, module=name, component=kind, chunk_ordinal=ordinal,
            capture_ordinal=len(self.records), shape=list(value.shape), stride=list(value.stride()),
            dtype=str(value.dtype), device=str(value.device), bytes=size,
            source_data_ptr=value.data_ptr(), source_storage_offset=value.storage_offset(),
            source_version=value._version, clone_data_ptr=clone.data_ptr(),
            clone_stride=list(clone.stride()), source_phase='original_forward' if kind != 'G_B' else 'immediate_native_expand_output_VJP',
            original_arithmetic_unchanged=True, input_gradient_returned_unchanged=kind == 'G_B'))

    def _forward_hook(self, name, kind):
        def hook(module, inputs, output):
            if self.context is not None and self.context[0] == name:
                self.retain(name, self.context[1], kind, output)
            return None
        return hook

    def _gradient_hook(self, name):
        def hook(module, inputs, output):
            if self.context is None or self.context[0] != name:
                return None
            ordinal = self.context[1]
            key = self.key(name, ordinal, 'G_B_hook')
            require(key not in self.hook_keys and output.requires_grad,
                    'One original native expand output gradient hook per source chunk')
            self.hook_keys.add(key)
            def incoming(gradient):
                require(self.marker_value is not None and self.phase_value == 'backward'
                        and self.runtime.completed_updates == 0 and not self.runtime.done,
                        'Immediate incoming G_B before original Adam1')
                self.retain(name, ordinal, 'G_B', gradient)
                return gradient
            self.handles.append(output.register_hook(incoming))
            return None
        return hook

    def export(self, parameters, parameter_names, optimizer, output, rank):
        require(self.runtime.done and self.runtime.completed_updates == 1 and self.marker_value is not None
                and self.context is None and self.phase_value is None
                and self.phases == ['forward', 'backward', 'forward', 'backward'] and rank == self.runtime.rank
                and Path(output).resolve() == self.output.resolve() and parameter_names == self.names
                and len(parameters) == 220 and not self.exported,
                'One terminal diagnostic after genuine original reset Adam1')
        require(all(int(optimizer.state[p]['step'].item()) == 1 for p in parameters), 'All220 original Adam1 steps')
        expected = {self.key(name, ordinal, kind) for name in TARGETS for ordinal in (0, 1)
                    for kind in ('X', 'Z', 'base_output', 'G_B')}
        expected |= {self.key(name, None, kind) for name in TARGETS for kind in ('A', 'B')}
        require((set(self.values) == expected and all(v == [0, 1] for v in self.chunks.values()))
                if self.selected else not self.values and not self.records and self.bytes == 0,
                'Selected40 components only; all other ranks capture zero')
        self.dist.barrier()
        self.torch.cuda.synchronize(self.runtime.device)
        require(all(event.query() for event in self.events), 'Clone writes quiescent before diagnostic D2H')
        metadata = self.output/f'rank{rank}.first-local.json'
        require(not metadata.exists(), 'Create-only observer metadata')
        payload = None
        if self.selected:
            from safetensors.torch import save_file
            target = self.output/f'rank{rank}.first-local.safetensors'
            temp = target.with_suffix(target.suffix + '.tmp')
            require(not target.exists() and not temp.exists(), 'Create-only diagnostic operand payload')
            cpu = {name: value.contiguous().cpu() for name, value in self.values.items()}
            save_file(cpu, str(temp))
            require(temp.stat().st_size <= ARTIFACT_CAP, '384MiB producer artifact bound; fit unknown')
            digest = hashlib.sha256(temp.read_bytes()).hexdigest()
            temp.rename(target)
            payload = dict(path=str(target), bytes=target.stat().st_size, sha256=digest)
        record = dict(schema='sft31_first_local_divergence_capture_v1', arm=self.arm, rank=rank,
            selected=self.selected, original_example=self.example, target_original_example_index=4,
            original_corpus_batch=self.plan['original_corpus']['batches'][0], marker=list(self.marker_value),
            original_phase_order=self.phases,
            actual_productive_updates=1, trainable_parameter_count=220, parameter_names=self.names,
            tensors=self.records, captured_tensor_bytes=self.bytes, payload=payload,
            GPU_clones_retained_through_quiescence_and_successful_export=True,
            productive_CPU_staging=False, export_after_original_Adam_and_final_sync=True,
            first_forward_chunk_context_inverse=True, checkpoint_replay_captured=False,
            qv_source_sha256=self.plan['numerical_capture']['contract']['qv_source_sha256'],
            native_BF16_LoRA_source_sha256=LORA_SHA,
            numerical_qualified=False, finite_qualified=False, performance_qualified=False,
            fit_qualified=False, pilot_quality_qualified=False, training_quality_qualified=False,
            operation_acceptance_threshold=None, whole_gradient_threshold=None)
        encoded = (json.dumps(record, indent=2, allow_nan=False) + '\n').encode()
        require(len(encoded) <= 2*2**20, '2MiB metadata cap')
        with metadata.open('xb') as handle:
            handle.write(encoded)
        self.exported = True
        self.values.clear()
        self.events.clear()

    def restore(self):
        if self.forward_class is not None:
            require(self.forward_class.forward is self.installed_forward, 'Own exact private observer body')
            self.forward_class.forward = self.original_forward
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()
        # Failure buffers and events remain retained until process/device cleanup.

def verify(active, plan, arm, worker):
    """Metadata and producer-hash/stat postcheck; does not reread operand payload."""
    active = Path(active)
    batch = plan['original_corpus']['batches'][0]
    selected_rank = 4 if arm == 'control' else 5
    total = 0
    for rank in range(6):
        path = active/f'rank{rank}.first-local.json'
        require(not path.is_symlink() and path.stat().st_size <= 2*2**20,
                'Bounded original rank observer metadata')
        row = worker.read(path)
        expected = (worker._placement.witness(worker._placement.prior.load_policy(), 0, rank)
                    if arm == 'candidate' else batch['per_rank'][rank])
        require(row['schema'] == 'sft31_first_local_divergence_capture_v1' and row['arm'] == arm
                and row['rank'] == rank and row['selected'] == (rank == selected_rank)
                and row['original_example'] == expected and row['original_corpus_batch'] == batch
                and row['target_original_example_index'] == 4
                and row['marker'][:3] == [1, 0, batch['sha256']] and len(row['marker'][3]) == 64
                and row['marker'][4] == batch['global_target_tokens']
                and row['original_phase_order'] == ['forward', 'backward', 'forward', 'backward']
                and row['actual_productive_updates'] == 1 and row['trainable_parameter_count'] == 220
                and len(row['parameter_names']) == len(set(row['parameter_names'])) == 220,
                'Original assignment/example/objective/reset Adam1 and phase joins')
        require(row['GPU_clones_retained_through_quiescence_and_successful_export']
                and not row['productive_CPU_staging'] and row['export_after_original_Adam_and_final_sync']
                and row['first_forward_chunk_context_inverse'] and not row['checkpoint_replay_captured']
                and row['qv_source_sha256'] == plan['numerical_capture']['contract']['qv_source_sha256']
                and row['native_BF16_LoRA_source_sha256'] == LORA_SHA
                and all(row[key] is False for key in ('numerical_qualified', 'finite_qualified',
                    'performance_qualified', 'fit_qualified', 'pilot_quality_qualified', 'training_quality_qualified'))
                and row['operation_acceptance_threshold'] is None and row['whole_gradient_threshold'] is None,
                'Diagnostic source/lifetime and all numerical/fit/quality holds')
        if rank == selected_rank:
            keys = {Capture.key(name, ordinal, kind) for name in TARGETS for ordinal in (0, 1)
                    for kind in ('X', 'Z', 'base_output', 'G_B')}
            keys |= {Capture.key(name, None, kind) for name in TARGETS for kind in ('A', 'B')}
            tensors = row['tensors']
            require(len(tensors) == len(keys) == 40 and {v['name'] for v in tensors} == keys
                    and [v['capture_ordinal'] for v in tensors] == list(range(40))
                    and sum(v['bytes'] for v in tensors) == row['captured_tensor_bytes'] <= MAX_CLONE_BYTES,
                    'Exactly40 source-ordinal selected components and bounded clones')
            for value in tensors:
                name, ordinal, kind = value['module'], value['chunk_ordinal'], value['component']
                shape = ([32, 5376] if kind == 'A' else [TARGETS[name], 32] if kind == 'B'
                         else [1, 1024 if ordinal == 0 else 603,
                               5376 if kind == 'X' else 32 if kind == 'Z' else TARGETS[name]])
                require(value['shape'] == shape and value['dtype'] == 'torch.bfloat16'
                        and value['name'] == Capture.key(name, ordinal, kind)
                        and value['bytes'] == 2 * math.prod(shape)
                        and value['source_data_ptr'] != value['clone_data_ptr']
                        and value['original_arithmetic_unchanged']
                        and value['source_phase'] == ('immediate_native_expand_output_VJP' if kind == 'G_B' else 'original_forward')
                        and value['input_gradient_returned_unchanged'] == (kind == 'G_B'),
                        'Exact component shape/storage/native incoming-gradient boundary')
            ref = row['payload']; target = active/f'rank{rank}.first-local.safetensors'
            require(set(ref) == {'path', 'bytes', 'sha256'} and ref['path'] == str(target)
                    and target.is_file() and not target.is_symlink() and target.stat().st_size == ref['bytes'] <= ARTIFACT_CAP
                    and len(ref['sha256']) == 64 and ref['bytes'] >= row['captured_tensor_bytes'],
                    'Producer operand hash/stat retained without second payload read')
            total += ref['bytes']
        else:
            require(row['payload'] is None and row['tensors'] == [] and row['captured_tensor_bytes'] == 0,
                    'Other five ranks capture no operands')
    worker.write(active/'all-rank-first-local-capture-closure.json', dict(passed=True, arm=arm,
        actual_productive_updates=1, target_original_example_index=4, selected_rank=selected_rank,
        operand_components=40, payload_bytes=total, native_producer_payload_SHA_retained=True,
        independent_payload_SHA=False, numerical_qualified=False, finite_qualified=False,
        fit_qualified=False, performance_qualified=False, pilot_quality_qualified=False,
        complete_cycle_qualified=False, operation_acceptance_threshold=None))
