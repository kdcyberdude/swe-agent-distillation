"""Private native FSDP incoming-gradient capture; no framework import on load."""
import ast
import hashlib
import inspect
import json
from pathlib import Path

COLLECTIVES_SHA = '47a1eb2da6636cec4a59d5ca4edf3fa4c60f2b974e3be0d2474e05895e1ebc6c'
PARAM_GROUP_SHA = '352b8369138d5947dbb968c23db867ecdb1aac808ff7c7d21a529d80414c474d'
CAP = 128 * 2**20
ANCHOR = '    if reduce_scatter_group is None:\n        world_size = 1'
CALL = '''    _capture_incoming(fsdp_params, unsharded_grads, reduce_scatter_group,
        all_reduce_group, orig_dtype, reduce_dtype, device, gradient_divide_factor,
        force_sum_reduction_for_comms, predivide_factor, postdivide_factor,
        reduce_scatter_op, all_reduce_op, all_reduce_grads, partial_reduce_output)
'''

def require(value, message):
    if not value:
        raise ValueError(message)

def reduction_source(source):
    require(source.count(ANCHOR) == 1 and '_capture_incoming' not in source,
            'One native pre-copy/pre-cast capture seam')
    changed = source.replace(ANCHOR, CALL + ANCHOR, 1)
    require(changed.replace(CALL, '', 1) == source, 'Whole native reduction inverse')
    tree = ast.parse(changed)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    calls = [(n.lineno, ast.unparse(n.func)) for n in ast.walk(function)
             if isinstance(n, ast.Call)]
    capture_line = next(line for line, name in calls if name == '_capture_incoming')
    copy_line = next(line for line, name in calls if name == 'foreach_reduce_scatter_copy_in')
    clear_line = next(line for line, name in calls if name == 'unsharded_grads.clear')
    require(capture_line < copy_line < clear_line, 'Incoming gradients precede native copy and clear')
    return changed

def layout(shape, shard_dim, world):
    """Exact native chunk/cat then dim0 padding, metadata arithmetic only."""
    shape = list(shape)
    require(world == 6 and shape and all(type(v) is int and v > 0 for v in shape)
            and 0 <= shard_dim < len(shape), 'Original six-rank represented shape')
    if shard_dim != 0:
        require(shape[shard_dim] % world == 0, 'Native even non-dim0 sharding')
        shape[0] *= world
        shape[shard_dim] //= world
    shape[0] = ((shape[0] + world - 1) // world) * world
    numel = 1
    for size in shape:
        numel *= size
    return shape, numel

class Capture:
    def __init__(self, arm, plan, output, example):
        self.arm, self.plan, self.output, self.example = arm, plan, Path(output), example
        self.names = self.parameters = self.torch = self.dist = self.runtime = None
        self.original_reduce = self.caller = None
        self.marker_value = None
        self.values, self.records, self.groups, self.events = {}, [], [], []
        self.bytes = 0
        self.exported = False

    def install(self, policy, runtime):
        import torch
        import torch.distributed as dist
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as caller
        native = caller.foreach_reduce
        source_path = Path(inspect.getsourcefile(inspect.unwrap(native))).resolve()
        caller_path = Path(caller.__file__).resolve()
        require(hashlib.sha256(source_path.read_bytes()).hexdigest() == COLLECTIVES_SHA
                and hashlib.sha256(caller_path.read_bytes()).hexdigest() == PARAM_GROUP_SHA,
                'Exact installed native reduction and caller')
        pairs = [(name, parameter) for name, parameter in policy.named_parameters()
                 if parameter.requires_grad]
        require(len(pairs) == 220 and len({name for name, _ in pairs}) == 220
                and all('lora_' in name for name, _ in pairs), 'Exactly220 original named LoRA parameters')
        self.names = [name for name, _ in pairs]
        self.parameters = {id(parameter): name for name, parameter in pairs}
        require(len(self.parameters) == 220, 'No trainable parameter aliases')
        self.torch, self.dist, self.runtime = torch, dist, runtime
        source = inspect.getsource(native)
        scope = {**inspect.unwrap(native).__globals__, '_capture_incoming': self.incoming}
        exec(compile(reduction_source(source), str(source_path) + ':private_capture_inverse', 'exec'), scope)
        replacement = scope['foreach_reduce']
        self.caller, self.original_reduce = caller, native
        require(caller.foreach_reduce is native, 'Actual original caller before private binding')
        caller.foreach_reduce = replacement
        self.installed_reduce = replacement

    def marker(self, step, batch, digest, initial_sha, targets):
        if step == 0:
            return
        require(step == 1 and batch == 0 and digest == self.plan['original_corpus']['batches'][0]['sha256']
                and targets == self.plan['original_corpus']['batches'][0]['global_target_tokens']
                and len(initial_sha) == 64, 'Reset Adam1 original batch/objective and adapter identity')
        value = (step, batch, digest, initial_sha, targets)
        require(self.marker_value in (None, value), 'Idempotent exact marker across native scopes')
        self.marker_value = value

    def incoming(self, params, grads, rs, ar, orig_dtype, reduce_dtype, device,
                 divide_factor, force_sum, predivide, postdivide, rs_op, ar_op,
                 all_reduce_grads, partial_reduce_output):
        if self.marker_value is None:
            return
        require(self.runtime.completed_updates == 0 and not self.runtime.done
                and str(device) == str(self.runtime.device) and device.type == 'cuda'
                and len(params) == len(grads) > 0 and rs is not None and rs.size() == 6
                and ar is None and all_reduce_grads and partial_reduce_output is None,
                'Original Adam1 local incoming-gradient phase; no unreviewed accumulation/HSDP')
        names = [self.parameters.get(id(param.sharded_param)) for param in params]
        require(all(name is not None and name not in self.values for name in names)
                and len(set(names)) == len(names), 'Native FSDP parameter/name joins are unique')
        require(self.dist.get_process_group_ranks(rs) == list(range(6)), 'Exact native group rank order')
        added = sum(grad.numel() * grad.element_size() for grad in grads)
        require(self.bytes + added + 65536 <= CAP, '128MiB/rank capture with header reserve; never truncate')
        require(all(grad.device == self.runtime.device and grad.is_floating_point()
                    and not grad.is_sparse for grad in grads), 'Original dense CUDA represented gradients')
        group = dict(index=len(self.groups), rank_order=self.dist.get_process_group_ranks(rs),
            backend=str(self.dist.get_backend(rs)), orig_dtype=str(orig_dtype),
            incoming_dtypes=[str(grad.dtype) for grad in grads], reduce_dtype=str(reduce_dtype),
            gradient_divide_factor=divide_factor, force_sum_reduction_for_comms=bool(force_sum),
            predivide_factor=predivide, postdivide_factor=postdivide,
            reduce_scatter_op=str(rs_op), all_reduce_op=str(ar_op), all_reduce_group=None,
            all_reduce_grads=bool(all_reduce_grads), partial_reduce_output_absent=True,
            torch_version=self.torch.__version__, CUDA_build_version=self.torch.version.cuda,
            NCCL_version=list(self.torch.cuda.nccl.version()),
            source_sha256=COLLECTIVES_SHA, caller_source_sha256=PARAM_GROUP_SHA,
            capture_stage='incoming unsharded_grads before native reshuffle/copy/cast/clear/predivide')
        json.dumps(group, allow_nan=False)
        offset = 0
        for name, param, grad in zip(names, params, grads):
            padded, numel = layout(list(grad.shape), param.fsdp_placement.dim, 6)
            value = grad.detach().clone(memory_format=self.torch.preserve_format)
            require(value.shape == grad.shape and value.dtype == grad.dtype and value.device == grad.device
                    and value.data_ptr() != grad.data_ptr(), 'Detached clone preserves represented values and isolates storage')
            self.values[name] = value
            self.records.append(dict(name=name, group_index=group['index'], shape=list(grad.shape),
                stride=list(grad.stride()), dtype=str(grad.dtype), device=str(grad.device),
                source_data_ptr=grad.data_ptr(), source_storage_offset=grad.storage_offset(),
                source_version=grad._version, clone_data_ptr=value.data_ptr(),
                clone_storage_offset=value.storage_offset(), clone_shape=list(value.shape),
                clone_stride=list(value.stride()), bytes=grad.numel() * grad.element_size(),
                shard_dim=param.fsdp_placement.dim, native_padded_copy_shape=padded,
                native_reduce_input_element_offset=offset,
                native_reduce_output_element_offset=offset // 6, native_padded_input_numel=numel,
                sharded_size=list(param.sharded_size), sharded_stride=list(param.contiguous_sharded_stride)))
            offset += numel
        event = self.torch.cuda.Event()
        event.record(self.torch.cuda.current_stream(self.runtime.device))
        self.events.append(event)
        self.groups.append(group)
        self.bytes += added

    def export(self, parameters, parameter_names, optimizer, output, rank):
        require(self.runtime.done and self.runtime.completed_updates == 1 and self.marker_value is not None
                and rank == self.runtime.rank and Path(output).resolve() == self.output.resolve()
                and parameter_names == self.names and len(parameters) == 220
                and set(self.values) == set(self.names) and len(self.records) == 220
                and not self.exported, 'One complete220 local capture after genuine reset Adam1')
        for parameter in parameters:
            require(int(optimizer.state[parameter]['step'].item()) == 1, 'Original Adam1 terminal step')
        self.dist.barrier()
        self.torch.cuda.synchronize(self.runtime.device)
        require(all(event.query() for event in self.events), 'All clone writes complete before diagnostic D2H')
        from safetensors.torch import save_file
        target = self.output / f'rank{rank}.pre-reduction.safetensors'
        temp = target.with_suffix(target.suffix + '.tmp')
        metadata = self.output / f'rank{rank}.pre-reduction.json'
        require(not target.exists() and not temp.exists() and not metadata.exists(), 'Create-only diagnostic publication')
        cpu = {name: self.values[name].contiguous().cpu() for name in self.names}
        save_file(cpu, str(temp))
        require(temp.stat().st_size <= CAP, 'Actual payload/header cap, no fit inference')
        payload_sha = hashlib.sha256(temp.read_bytes()).hexdigest()
        temp.rename(target)
        record = dict(schema='sft31_original_local_pre_reduction_capture_v1', arm=self.arm, rank=rank,
            original_example=self.example, original_corpus_batch=self.plan['original_corpus']['batches'][0],
            marker=list(self.marker_value), actual_productive_updates=1, parameter_names=self.names,
            parameter_count=220, payload=dict(path=str(target), bytes=target.stat().st_size, sha256=payload_sha),
            captured_tensor_bytes=self.bytes, groups=self.groups, tensors=self.records,
            clones_retained_through_quiescence_and_successful_export=True,
            productive_CPU_staging=False, export_after_original_Adam_and_final_sync=True,
            finite_qualified=False, numerical_qualified=False, performance_qualified=False,
            pilot_quality_qualified=False, training_quality_qualified=False,
            reduction_error_envelope=None, paired_comparison=None)
        encoded = (json.dumps(record, indent=2, allow_nan=False) + '\n').encode()
        require(len(encoded) <= 2 * 2**20, '2MiB capture metadata cap')
        with metadata.open('xb') as handle:
            handle.write(encoded)
        self.exported = True
        self.values.clear()
        self.events.clear()

    def restore(self):
        if self.caller is not None:
            require(self.caller.foreach_reduce is self.installed_reduce, 'Capture owns exact process-private caller binding')
            self.caller.foreach_reduce = self.original_reduce
