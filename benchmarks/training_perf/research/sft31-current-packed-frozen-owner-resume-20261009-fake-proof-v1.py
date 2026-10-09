"""Source-only stdlib fakes. No installed Torch/vllm/safetensors is imported."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
from dataclasses import dataclass
import ast, hashlib, json, math, sys, time

PREFIX = "sft31-current-packed-frozen-owner-resume-20261009-"
HERE = Path(__file__).resolve().parent
SOURCE = HERE / (PREFIX + "owner-v1.py")
CHECKS = []


def check(name, value):
    if not value:
        raise AssertionError(name)
    CHECKS.append(name)


def rejected(name, fn):
    try:
        fn()
    except ValueError:
        CHECKS.append(name)
    else:
        raise AssertionError(name)


@dataclass(frozen=True)
class Device:
    type: str = "cuda"
    index: int = 2

    def __str__(self):
        return f"{self.type}:{self.index}"


DEVICE = Device()


class Tensor:
    def __init__(self, shape, dtype="BF16", data=None, contiguous=True):
        self.shape, self.dtype, self.device = tuple(shape), dtype, DEVICE
        self.data, self._contiguous, self._version = data, contiguous, 0
        self.matmul_witness = None

    def stride(self):
        dims = self.shape
        return tuple(math.prod(dims[i + 1:]) for i in range(len(dims)))

    def storage_offset(self):
        return 0

    def data_ptr(self):
        return id(self)

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 4 if self.dtype == "I32" else 2

    def is_contiguous(self):
        return self._contiguous

    def t(self):
        rows, cols = self.shape
        data = [list(row) for row in zip(*self.data)] if self.data is not None else None
        return Tensor((cols, rows), self.dtype, data, False)

    def contiguous(self):
        return Tensor(self.shape, self.dtype, self.data)

    def reshape(self, *shape):
        shape = list(shape)
        if -1 in shape:
            shape[shape.index(-1)] = self.numel() // math.prod(x for x in shape if x != -1)
        assert math.prod(shape) == self.numel()
        out = Tensor(shape, self.dtype)
        out.matmul_witness = self.matmul_witness
        return out

    def matmul(self, weight):
        assert len(self.shape) == 2 and self.shape[1] == weight.shape[0]
        out = Tensor((self.shape[0], weight.shape[1]), self.dtype)
        out.matmul_witness = (self.shape, weight.shape)
        return out


class Parameter:
    def __init__(self, shape, trainable=False):
        self.shape, self.requires_grad = shape, trainable
        self.is_meta, self.dtype = True, "BF16"


class Linear:
    def __init__(self, spec):
        self._actor_native_marlin_spec = spec
        self.weight, self.bias = Parameter(spec["shape"]), None
        self.forward = self.original_forward

    def original_forward(self, inputs):
        raise AssertionError("old dense-weight wrapper must not run after install")

    def register_parameter(self, name, value):
        assert name == "weight"
        self.weight = value


class Policy:
    def __init__(self):
        self.embed = Parameter((128, 32))
        self.head = self.embed
        self.norm = Parameter((32,))
        self.loras = [(f"lora.{i}", Parameter((2, 32), True)) for i in range(220)]
        self.layers = []
        for i in range(410):
            stem = f"model.language_model.layers.{i}.proj"
            spec = {"path": "fake-checkpoint", "stem": stem, "shape": (64, 32),
                    "group_stems": (stem,), "group_shape": (64, 32),
                    "output_slice": (0, 64), "layer": i, "checkpoint_stat": (1, 2, 3, 4)}
            self.layers.append(Linear(spec))
        a, b = [x._actor_native_marlin_spec["stem"] for x in self.layers[:2]]
        for i in range(2):
            self.layers[i]._actor_native_marlin_spec.update(group_stems=(a, b, b), group_shape=(192, 32), layer=0)
        self.fail_once = False

    def named_modules(self):
        return [(f"layers.{i}", x) for i, x in enumerate(self.layers)]

    def named_parameters(self):
        return [("embed.weight", self.embed), ("norm.weight", self.norm)] + [
            (f"layers.{i}.weight", x.weight) for i, x in enumerate(self.layers) if x.weight is not None] + self.loras

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def state_dict(self):
        values = dict(self.named_parameters())
        values["head.weight"] = self.head
        if self.fail_once and self.layers[0].weight is None:
            self.fail_once = False
            values["injected_bad_key"] = self.norm
        return values


class Function:
    @classmethod
    def apply(cls, inputs, spec):
        cls.latest_ctx = SimpleNamespace(needs_input_grad=(True, False))
        return cls.forward(cls.latest_ctx, inputs, spec)


def cat(tensors, dim):
    assert dim == 0 and len({(x.shape[1], x.dtype) for x in tensors}) == 1
    return Tensor((sum(x.shape[0] for x in tensors), tensors[0].shape[1]), tensors[0].dtype,
                  [row[:] for x in tensors for row in x.data])


TORCH = SimpleNamespace(int32="I32", bfloat16="BF16", nn=SimpleNamespace(Linear=Linear),
                        autograd=SimpleNamespace(Function=Function), cat=cat,
                        cuda=SimpleNamespace(current_device=lambda: 2),
                        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(
                            allow_bf16_reduced_precision_reduction=False))))


class Native:
    def __init__(self):
        self._CPU_CACHE, self._GPU_CACHE = {}, {}
        self._CPU_PREPARED_MIRROR_ENABLED, self._NO_CPU_MIRROR_DEVICE = False, None
        self._METRICS = {"native_repack_calls": 0}
        self._native_prepared = lambda *_: (_ for _ in ()).throw(AssertionError("original staging called"))
        self._native_forward = self.native_forward
        self.transitions = []

    def checkpoint_stat(self, path):
        assert path == "fake-checkpoint"
        return (1, 2, 3, 4)

    def _current_layer(self, device, layer):
        cache = self._GPU_CACHE.get(device)
        if cache is None or cache["layer"] != layer:
            self.transitions.append(layer)
            self._GPU_CACHE[device] = cache = {"layer": layer, "items": {}, "bytes": 0}
        return cache

    def _cache_current_layer(self, device, layer, key, prepared):
        cache = self._current_layer(device, layer)
        if key not in cache["items"]:
            size = sum(x.numel() * x.element_size() for x in prepared)
            assert cache["bytes"] + size <= 306561024
            cache["items"][key] = prepared
            cache["bytes"] += size
        return cache["items"][key]

    def clear_native_marlin_gpu_cache(self):
        self._GPU_CACHE.clear()

    def native_forward(self, inputs, spec):
        self._native_prepared(spec, inputs.device)
        return Tensor((*inputs.shape[:-1], spec["shape"][0]))


LOADED = []


def load(path, stem, device):
    assert path == "fake-checkpoint" and device == DEVICE
    LOADED.append(stem)
    tag = int(stem.split(".")[3])
    return (Tensor((64, 4), "I32", [[tag * 10000 + row * 10 + col for col in range(4)] for row in range(64)]),
            Tensor((64, 1), "BF16", [[tag * 10000 + row] for row in range(64)]))


CALLS = []


def repack(value, **kwargs):
    CALLS.append(("q", value.shape, value.data, value.is_contiguous(), kwargs))
    return Tensor((kwargs["size_k"] // 16, kwargs["size_n"] * 2), "I32")


def permute(value, **kwargs):
    CALLS.append(("s", value.shape, value.data, value.is_contiguous(), kwargs))
    return Tensor(value.shape, "BF16")


def main():
    started = time.monotonic()
    source = SOURCE.read_text()
    check("no installed framework import at owner module load", all(
        not isinstance(node, (ast.Import, ast.ImportFrom)) or isinstance(node, ast.ImportFrom) and node.module == "types"
        for node in ast.parse(source).body))
    namespace = {"__name__": "private_owner_source_fake"}
    exec(compile(source, str(SOURCE), "exec"), namespace)
    make_owner = lambda native, **kw: namespace["RawOwner"](TORCH, native,
        lambda q, s: Tensor((q.shape[0], q.shape[1] * 8)), load, DEVICE, 500000, **kw)
    rejected("default off before side effects", lambda: make_owner(Native()))
    native, policy = Native(), Policy()
    owner = make_owner(native, root_admitted=True)
    before_params, before_state = tuple(policy.named_parameters()), tuple(policy.state_dict())
    modules, weights, forwards = tuple(policy.layers), tuple(x.weight for x in policy.layers), tuple(x.forward for x in policy.layers)
    original_prepared, original_forward = native._native_prepared, native._native_forward
    binding = namespace["install_into_meta_policy"](policy, owner)
    check("exact410 registration removal", all(x.weight is None for x in policy.layers) and len(before_state) - len(policy.state_dict()) == 410)
    check("220 LoRA names objects order", tuple((n, p) for n, p in policy.named_parameters() if p.requires_grad) == tuple(policy.loras))
    check("residual objects module identity tied head", tuple(policy.layers) == modules and policy.head is policy.embed and policy.norm is before_params[1][1])
    check("unchanged original native forward function", native._native_forward is original_forward)
    spec = policy.layers[0]._actor_native_marlin_spec
    saved_modules = {}
    module_names = ["vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.quantization", "vllm.model_executor.layers.quantization.utils"]
    try:
        for name in module_names:
            saved_modules[name] = sys.modules.get(name)
            module = ModuleType(name); module.__path__ = []
            sys.modules[name] = module
        sys.modules["vllm"]._custom_ops = SimpleNamespace(gptq_marlin_repack=repack)
        sys.modules[module_names[-1]].marlin_utils = SimpleNamespace(marlin_padded_nk=lambda n, k, g: (n, k), marlin_permute_scales=permute)
        prepared = owner.prepared(spec, DEVICE)
        a, b = [owner.raw(spec, stem) for stem in spec["group_stems"][:2]]
        q_expected = cat([a[0], b[0], b[0]], 0).t().contiguous()
        s_expected = cat([a[1], b[1], b[1]], 0).t().contiguous()
        check("ordered cat transpose exact discrete layout", CALLS[0][2] == q_expected.data and CALLS[1][2] == s_expected.data)
        check("native repack kwargs and scale permutation", CALLS[0][4] == dict(size_k=32, size_n=192, num_bits=4, is_a_8bit=False) and CALLS[1][4] == dict(size_k=32, size_n=192, group_size=32, is_a_8bit=False) and CALLS[0][3] and CALLS[1][3])
        check("duplicate group member dedup resident storage", owner.raw_misses == 2 and owner.raw_bytes == 2304 and len(LOADED) == 2)
        check("original prepared cache identity on hit", owner.prepared(spec, DEVICE) is prepared and len(CALLS) == 2)
        rejected("raw mutation rejected on prepared cache hit", lambda: mutate_then_hit(owner, spec, a[0]))
        a[0]._version -= 1
        inputs = Tensor((1, 13, 32))
        out = policy.layers[0].forward(inputs)
        function = policy.layers[0].forward.__func__.__closure__[0].cell_contents
        ctx = function.latest_ctx
        check("descriptor-only autograd context", set(vars(ctx)) == {"needs_input_grad", "spec", "owner_generation"} and all(not isinstance(x, Tensor) for x in vars(ctx).values()))
        grad, _ = function.backward(ctx, Tensor((1, 13, 64)))
        check("original BF16 input VJP reshape matmul geometry", grad.shape == (1, 13, 32) and grad.matmul_witness == ((13, 64), (64, 32)))
        TORCH.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        rejected("original reduction flag gate", lambda: function.backward(ctx, Tensor((1, 13, 64))))
        TORCH.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        changed = dict(spec); changed["output_slice"] = (1, 64)
        rejected("selector descriptor mutation gate", lambda: owner.validate(changed))
        owner.prepared(policy.layers[2]._actor_native_marlin_spec, DEVICE)
        check("original single-layer cache eviction", native._GPU_CACHE[2]["layer"] == 2 and len(native._GPU_CACHE[2]["items"]) == 1)
        old = owner.raw_misses
        owner.raw_cap_bytes = owner.raw_bytes
        rejected("raw cap before loader", lambda: owner.raw(policy.layers[3]._actor_native_marlin_spec, policy.layers[3]._actor_native_marlin_spec["stem"]))
        check("cap rejection no loader call", owner.raw_misses == old)
        binding.restore_meta()
        check("whole meta source inverse objects names order", tuple(policy.named_parameters()) == before_params and tuple(policy.state_dict()) == before_state and tuple(x.weight for x in policy.layers) == weights and tuple(x.forward for x in policy.layers) == forwards)
        check("native hook cache owner cleanup inverse", native._native_prepared is original_prepared and not owner.raw_items and owner.raw_bytes == 0 and not native._GPU_CACHE and native._NO_CPU_MIRROR_DEVICE is None)
        rejected("stale backward invalidated", lambda: function.backward(ctx, Tensor((1, 13, 64))))
    finally:
        for name, value in saved_modules.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value
    failed_policy = Policy(); failed_policy.fail_once = True
    failed_native = Native(); failed_owner = make_owner(failed_native, root_admitted=True)
    rollback_weights = tuple(x.weight for x in failed_policy.layers)
    rejected("post-install failure triggers complete rollback", lambda: namespace["install_into_meta_policy"](failed_policy, failed_owner))
    check("rollback original registrations and inactive owner", tuple(x.weight for x in failed_policy.layers) == rollback_weights and not failed_owner.active)
    missing_policy = Policy(); missing_policy.layers[0]._actor_native_marlin_spec["group_stems"] = ("missing",)
    missing_owner = make_owner(Native(), root_admitted=True)
    rejected("group closure rejected before mutation", lambda: namespace["install_into_meta_policy"](missing_policy, missing_owner))
    check("no installed framework modules introduced", not any(n == "torch" or n == "triton" or n == "safetensors" or n == "vllm" for n in sys.modules))
    result = {"schema": "source-fake-proof-v1", "status": "PASS_source_fakes_only", "source": str(SOURCE), "source_sha256": hashlib.sha256(source.encode()).hexdigest(), "checks": CHECKS, "elapsed_seconds": time.monotonic() - started, "counts": {"native_frozen": 410, "trainable": 220}, "bounds": {"CPU": 45, "math_threads": 1, "RAM_cap_MiB": 512, "runtime_cap_seconds": 180}, "scope": "Registration/inverse and discrete mock layout. No actual model, tensors, framework, GPU, arithmetic, allocator, FSDP, quality, performance or residency-fit qualification."}
    out = HERE / (PREFIX + "fake-proof-result-v1.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": len(CHECKS), "elapsed_seconds": result["elapsed_seconds"], "result": str(out)}))


def mutate_then_hit(owner, spec, tensor):
    tensor._version += 1
    return owner.prepared(spec, DEVICE)


if __name__ == "__main__":
    main()
