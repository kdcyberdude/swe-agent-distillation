"""Private default-off raw frozen-weight owner; no framework import at module load.

Only meta-registration/layout fakes are qualified. Full training remains held.
Caller supplies pinned Torch/native/decode and explicitly admitted resource cap.
"""
from types import MethodType


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tensor_identity(value):
    return (tuple(value.shape), tuple(value.stride()), value.storage_offset(),
            value.dtype, str(value.device), value.data_ptr(), value._version)


class RawOwner:
    def __init__(self, torch, native, decode_weight, load_raw, device,
                 raw_cap_bytes, *, root_admitted=False):
        require(root_admitted, "Private raw owner is disabled without root admission")
        require(device.type == "cuda" and 0 < raw_cap_bytes <= 16473784320,
                "Explicit single-rank raw owner device/cap required")
        require(not native._CPU_CACHE and not native._GPU_CACHE
                and native._CPU_PREPARED_MIRROR_ENABLED is False,
                "Empty original caches and disabled CPU prepared mirror required")
        self.torch, self.native, self.decode_weight = torch, native, decode_weight
        self.load_raw, self.device, self.raw_cap_bytes = load_raw, device, raw_cap_bytes
        self.raw_items, self.shapes, self.descriptors = {}, {}, {}
        self.raw_bytes, self.raw_peak_bytes, self.raw_misses = 0, 0, 0
        self.generation, self.active = 0, False
        self.original_prepared = native._native_prepared
        self.original_no_cpu_device = native._NO_CPU_MIRROR_DEVICE

    def validate(self, spec):
        require(self.active, "Raw owner is closed or not installed")
        require(tuple(sorted(spec.items())) == self.descriptors[(spec["path"], spec["stem"])],
                "Original selector descriptor mutated")
        require(self.native.checkpoint_stat(spec["path"]) == spec["checkpoint_stat"],
                "Original immutable checkpoint changed")

    def raw(self, spec, stem):
        self.validate(spec)
        key = (spec["path"], stem)
        if key not in self.raw_items:
            n, k = self.shapes[key]
            expected_bytes = n * k * 9 // 16
            require(self.raw_bytes + expected_bytes <= self.raw_cap_bytes,
                    "Raw owner cap exceeded before loading")
            q, scales = self.load_raw(spec["path"], stem, self.device)
            require(q.dtype == self.torch.int32 and scales.dtype == self.torch.bfloat16
                    and tuple(q.shape) == (n, k // 8)
                    and tuple(scales.shape) == (n, k // 32)
                    and q.is_contiguous() and scales.is_contiguous()
                    and q.device == scales.device == self.device,
                    "Original raw I32/BF16 shape/layout/device differs")
            require(sum(t.numel() * t.element_size() for t in (q, scales)) == expected_bytes,
                    "Raw owner byte ledger differs")
            self.raw_items[key] = ((q, scales), tuple(tensor_identity(t) for t in (q, scales)))
            self.raw_bytes += expected_bytes
            self.raw_peak_bytes = max(self.raw_peak_bytes, self.raw_bytes)
            self.raw_misses += 1
        values, identities = self.raw_items[key]
        require(tuple(tensor_identity(t) for t in values) == identities,
                "Resident raw input mutated or changed layout")
        return values

    def prepared(self, spec, device):
        self.validate(spec)
        require(device == self.device and device.index == self.torch.cuda.current_device(),
                "Raw owner cannot stage on another rank device")
        require(not self.native._CPU_CACHE, "No prepared CPU mirror allowed")
        if self.native._NO_CPU_MIRROR_DEVICE is None:
            self.native._NO_CPU_MIRROR_DEVICE = device.index
        require(self.native._NO_CPU_MIRROR_DEVICE == device.index,
                "Original no-mirror single-device contract differs")
        cache = self.native._GPU_CACHE.get(device.index)
        key = (spec["path"], spec["group_stems"], spec["group_shape"])
        if cache is not None and cache["layer"] == spec["layer"] and key in cache["items"]:
            # Every raw member is version-checked even on prepared-cache hits.
            for stem in set(spec["group_stems"]):
                self.raw(spec, stem)
            return cache["items"][key]
        del cache
        self.native._current_layer(device.index, spec["layer"])
        arrays = {stem: self.raw(spec, stem) for stem in set(spec["group_stems"])}
        q_rows = self.torch.cat([arrays[stem][0] for stem in spec["group_stems"]], dim=0)
        s_rows = self.torch.cat([arrays[stem][1] for stem in spec["group_stems"]], dim=0)
        del arrays
        n, k = spec["group_shape"]
        require(tuple(q_rows.shape) == (n, k // 8)
                and tuple(s_rows.shape) == (n, k // 32), "Original ordered group differs")
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
        require(marlin.marlin_padded_nk(n, k, 32) == (n, k), "Original no-padding gate")
        q = ops.gptq_marlin_repack(q_rows.t().contiguous(),
                size_k=k, size_n=n, num_bits=4, is_a_8bit=False)
        scales = marlin.marlin_permute_scales(s_rows.t().contiguous(),
                size_k=k, size_n=n, group_size=32, is_a_8bit=False)
        del q_rows, s_rows
        self.native._METRICS["native_repack_calls"] += 1
        return self.native._cache_current_layer(device.index, spec["layer"], key, (q, scales))

    def close(self):
        require(self.native._native_prepared == self.prepared,
                "Owned native staging hook was replaced")
        self.active = False
        self.generation += 1
        self.native.clear_native_marlin_gpu_cache()
        self.raw_items.clear()
        self.raw_bytes = 0
        self.native._native_prepared = self.original_prepared
        self.native._NO_CPU_MIRROR_DEVICE = self.original_no_cpu_device


def checkpoint_raw_loader(path, stem, device):
    # Runtime only. One stem's mmap/host upload is released before the next load.
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as reader:
        q = reader.get_tensor(stem + ".weight_packed").to(device)
        scales = reader.get_tensor(stem + ".weight_scale").to(device)
    return q, scales


def owner_function(owner):
    torch, native = owner.torch, owner.native
    class OwnerFixedBase(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, spec):
            owner.validate(spec)
            ctx.spec, ctx.owner_generation = dict(spec), owner.generation
            # Immutable descriptors only: no dense W or activation saved here.
            return native._native_forward(inputs, spec)

        @staticmethod
        def backward(ctx, grad_output):
            if not ctx.needs_input_grad[0]:
                return None, None
            owner.validate(ctx.spec)
            require(owner.generation == ctx.owner_generation, "Autograd owner invalidated")
            require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
                    "Original BF16 reduction control required")
            q, scales = owner.raw(ctx.spec, ctx.spec["stem"])
            weight = owner.decode_weight(q, scales)
            require(tuple(weight.shape) == tuple(ctx.spec["shape"])
                    and weight.dtype == torch.bfloat16 and weight.device == owner.device
                    and weight.is_contiguous(), "Original temporary BF16 W differs")
            grad_input = grad_output.reshape(-1, weight.shape[0]).matmul(weight)
            shape = (*grad_output.shape[:-1], weight.shape[1])
            del weight
            return grad_input.reshape(*shape), None
    return OwnerFixedBase


class MetaBinding:
    def __init__(self, policy, owner, entries, state_keys):
        self.policy, self.owner, self.entries, self.state_keys = policy, owner, entries, state_keys

    def restore_meta(self):
        # This reversible proof is deliberately limited to the pre-FSDP/meta phase.
        require(all(p.is_meta for p in self.policy.parameters()),
                "Meta inverse is not valid after materialization/FSDP")
        self.owner.close()
        for module, weight, forward, _name in self.entries:
            module.register_parameter("weight", weight)
            module.forward = forward
        require(tuple(self.policy.state_dict()) == self.state_keys, "Meta state inverse failed")


def install_into_meta_policy(policy, owner, *, expected_native=410, expected_trainable=220):
    require(not owner.active and not owner.raw_items
            and all(p.is_meta for p in policy.parameters()), "Install after selector before FSDP only")
    before = tuple(policy.named_parameters())
    trainable = tuple((name, p) for name, p in before if p.requires_grad)
    entries = []
    shapes, descriptors = {}, {}
    for name, module in policy.named_modules():
        spec = getattr(module, "_actor_native_marlin_spec", None)
        if spec is None:
            continue
        weight = module.weight
        require(type(module) is owner.torch.nn.Linear and module.bias is None
                and weight is not None and not weight.requires_grad and weight.is_meta
                and weight.dtype == owner.torch.bfloat16
                and tuple(weight.shape) == tuple(spec["shape"]), "Original frozen native metadata differs")
        key = (spec["path"], spec["stem"])
        require(key not in shapes or shapes[key] == tuple(spec["shape"]), "Raw stem shape alias differs")
        signature = tuple(sorted(spec.items()))
        require(key not in descriptors or descriptors[key] == signature, "Raw stem descriptor alias differs")
        shapes[key], descriptors[key] = tuple(spec["shape"]), signature
        entries.append((module, weight, module.forward, name))
    require(len(entries) == expected_native and len(trainable) == expected_trainable,
            "Original410 native/220 trainable discovery failed")
    for module, _, _, _ in entries:
        spec = module._actor_native_marlin_spec
        require(all((spec["path"], stem) in shapes for stem in spec["group_stems"])
                and sum(shapes[(spec["path"], stem)][0] for stem in spec["group_stems"]) == spec["group_shape"][0]
                and all(shapes[(spec["path"], stem)][1] == spec["group_shape"][1] for stem in spec["group_stems"]),
                "Original group member registration/shape closure missing")
    removed = {name + ".weight" for _, _, _, name in entries}
    state_keys = tuple(policy.state_dict())
    expected_state = tuple(name for name in state_keys if name not in removed)
    function = owner_function(owner)
    def forward(module, inputs):
        return function.apply(inputs, module._actor_native_marlin_spec)
    changed = []
    try:
        for module, weight, original_forward, name in entries:
            module.register_parameter("weight", None)
            module.forward = MethodType(forward, module)
            changed.append((module, weight, original_forward, name))
        require(tuple(policy.state_dict()) == expected_state, "Only native frozen keys may disappear")
        require(tuple(policy.named_parameters()) == tuple((name, p) for name, p in before if name not in removed),
                "Remaining parameter names/objects/order changed")
        require(tuple((name, p) for name, p in policy.named_parameters() if p.requires_grad) == trainable,
                "Original LoRA identities/order changed")
    except Exception:
        for module, weight, original_forward, _ in changed:
            module.register_parameter("weight", weight)
            module.forward = original_forward
        raise
    owner.shapes, owner.descriptors = shapes, descriptors
    owner.active = True
    owner.native._native_prepared = owner.prepared
    return MetaBinding(policy, owner, entries, state_keys)
