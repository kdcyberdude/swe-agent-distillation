"""DRAFT ONLY: one-current-layer BF16 owner; not integrated/qualified on CUDA.

Frozen DTensors remain immutable shards. One gather occurs at layer-output
backward entry, outside projection/chunk callbacks. Explicit begin/end surround
one backward. Default native and loader paths are unchanged unless opted in.
"""
import math
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

WORLD = 6
MAX_PADDED_LAYER_BYTES = 1068039168


def prepare_ignored_projection_shards(policy, mesh):
    """Before FSDP: only selected410frozen native projections become metaDTensors."""
    selected = [module for module in policy.modules() if hasattr(module, '_actor_native_marlin_spec')]
    assert len(selected) == 410 and mesh.size() == WORLD
    ignored = set()
    rank = dist.get_rank()
    for module in selected:
        n, k = module.weight.shape
        assert module.weight.is_meta and module.weight.dtype == torch.bfloat16 and not module.weight.requires_grad
        rows = min(math.ceil(n / WORLD), max(0, n - rank * math.ceil(n / WORLD)))
        local = torch.empty((rows, k), device='meta', dtype=torch.bfloat16)
        value = DTensor.from_local(local, mesh, (Shard(0),), run_check=False,
                                   shape=(n, k), stride=(k, 1))
        module.weight = torch.nn.Parameter(value, requires_grad=False)
        ignored.add(module.weight)
    return ignored


def unpack_projection_batch(gathered, descriptors):
    """Rank-major gather→original contiguous projection orientation; exact bytes."""
    rank_major = gathered.view(WORLD, -1)
    weights, offset = {}, 0
    for stem, n, k in descriptors:
        padded_rows = math.ceil(n / WORLD)
        width = padded_rows * k
        # Each contiguous copy removes gaps between projections in rank-major
        # storage; padded rows are truncated, never used by the input VJP.
        weights[stem] = rank_major[:, offset:offset + width].contiguous().view(WORLD * padded_rows, k)[:n]
        offset += width
    assert offset == rank_major.shape[1]
    return weights


class LayerOwner:
    def __init__(self, policy):
        self.layers = list(policy.text_model.layers)
        assert len(self.layers) == 60
        self.entries = {layer: [] for layer in range(60)}
        self.current = None
        self.full = {}
        self.expected = None
        self.cursor = 0
        self.phase = 'idle'
        self.observations = []
        self.handles = []
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.compute_stream = torch.cuda.current_stream().cuda_stream
        for module in policy.modules():
            if not hasattr(module, '_actor_native_marlin_spec'):
                continue
            spec = module._actor_native_marlin_spec
            weight = module.weight
            assert isinstance(weight, DTensor) and weight.placements == (Shard(0),)
            assert not weight.requires_grad and weight.dtype == torch.bfloat16 and not weight.is_meta
            assert tuple(weight.shape) == tuple(spec['shape'])
            self.entries[spec['layer']].append((spec['stem'], module, weight._version))
        assert sum(map(len, self.entries.values())) == 410
        for layer, entries in self.entries.items():
            entries.sort(key=lambda item: item[0])
            descriptors = [(stem, *module.weight.shape) for stem, module, _ in entries]
            byte_count = sum(math.ceil(n / WORLD) * WORLD * k * 2 for _, n, k in descriptors)
            assert byte_count <= MAX_PADDED_LAYER_BYTES
            # Register after FSDP hooks. Identity output anchor's backward runs
            # before FSDP pre-backward and checkpoint saved-tensor unpack.
            self.handles.append(self.layers[layer].register_forward_hook(self._output_hook(layer)))

    def _output_hook(self, layer):
        def hook(module, args, output):
            if torch.is_grad_enabled() and output.requires_grad:
                assert isinstance(output, torch.Tensor)
                assert self.phase == 'training'
                return _BackwardEntry.apply(output, self, layer)
            return output
        return hook

    def begin_backward_step(self):
        assert self.phase == 'idle' and self.current is None and not self.full
        self.phase = 'training'
        self.expected = list(reversed(range(60)))
        self.cursor = 0

    def acquire(self, layer):
        assert torch.cuda.current_stream().cuda_stream == self.compute_stream
        assert self.phase == 'training' and self.cursor < len(self.expected)
        assert self.expected[self.cursor] == layer, 'No collective at per-chunk or replay-dependent order'
        self.release()
        entries = self.entries[layer]
        descriptors, pieces = [], []
        for stem, module, version in entries:
            weight = module.weight
            assert weight._version == version and not weight.requires_grad
            shard = weight.to_local().detach()
            assert shard.dtype == torch.bfloat16 and shard.device == torch.device('cuda', torch.cuda.current_device())
            n, k = weight.shape
            padded = shard.new_zeros((math.ceil(n / WORLD), k))
            padded[:shard.shape[0]].copy_(shard)
            pieces.append(padded.reshape(-1))
            descriptors.append((stem, n, k))
        packed = torch.cat(pieces)
        del pieces, padded
        assert packed.numel() * WORLD * 2 <= MAX_PADDED_LAYER_BYTES
        gathered = packed.new_empty(packed.numel() * WORLD)
        dist.all_gather_into_tensor(gathered, packed)
        self.full = unpack_projection_batch(gathered, descriptors)
        del gathered, packed
        self.current = layer
        self.cursor += 1
        self.observations.append({'layer': layer, 'logical_gather_output_bytes':
            sum(math.ceil(n / WORLD) * WORLD * k * 2 for _, n, k in descriptors),
            'retained_dense_bytes': sum(t.numel() * t.element_size() for t in self.full.values())})

    def weight(self, layer, stem):
        assert torch.cuda.current_stream().cuda_stream == self.compute_stream
        assert self.phase == 'training' and self.current == layer and stem in self.full
        return self.full[stem]

    def release(self):
        # All projection matmuls use the current compute stream. Next-layer
        # entry follows completion of the prior layer's input-gradient graph.
        # CUDA allocator stream safety applies; no cross-stream alias admitted.
        self.full.clear()
        self.current = None

    def end_backward_step(self):
        assert self.phase == 'training' and self.cursor == 60 and self.current == 0
        self.release()
        self.phase = 'idle'
        self.expected = None

    def abort(self):
        self.release()
        self.phase = 'idle'
        self.expected = None

    def apply(self, inputs, weight, spec):
        assert inputs.device == self.device
        assert any(stem == spec['stem'] and module.weight is weight
                   for stem, module, _ in self.entries[spec['layer']])
        return _ManagedBase.apply(inputs, weight, spec, self)


class _BackwardEntry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, owner, layer):
        ctx.owner, ctx.layer = owner, layer
        return output.view_as(output)

    @staticmethod
    def backward(ctx, gradient):
        ctx.owner.acquire(ctx.layer)
        return gradient, None, None


class _ManagedBase(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, spec, owner):
        import qat_actor_native_marlin_linear_v4 as native
        assert isinstance(weight, DTensor) and not weight.requires_grad
        assert weight.dtype == inputs.dtype == torch.bfloat16 and tuple(weight.shape) == tuple(spec['shape'])
        ctx.owner, ctx.spec = owner, spec
        if ctx.needs_input_grad[0]:
            # Retain one saved-tensor slot with global shape/dtype/device for
            # non-reentrant checkpoint, but never retain full gathered values.
            # DTensor saved-hook metadata/replay must be qualified on CUDA.
            ctx.save_for_backward(weight)
        return native._native_forward(inputs, spec)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (saved,) = ctx.saved_tensors
        assert isinstance(saved, DTensor) and tuple(saved.shape) == tuple(ctx.spec['shape'])
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
        full = ctx.owner.weight(ctx.spec['layer'], ctx.spec['stem'])
        gradient = grad_output.reshape(-1, full.shape[0]).matmul(full)
        return gradient.reshape(*grad_output.shape[:-1], full.shape[1]), None, None, None
