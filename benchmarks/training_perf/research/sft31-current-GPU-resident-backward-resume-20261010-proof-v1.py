"""Source/device checks only: no framework, represented payload or GPU calls."""
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-GPU-resident-backward-resume-20261010-"
ROOT = HERE.parents[2]
CHECKS = []


def check(value, label):
    if not value:
        raise AssertionError(label)
    CHECKS.append(label)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DeviceTensor:
    """Descriptor stub; it neither computes values nor proves actual CUDA casts."""
    def __init__(self, shape, dtype, device, log):
        self.shape, self.dtype, self.device, self.log = shape, dtype, device, log

    def cpu(self):
        self.log.append(("copy", self.device, "cpu", self.dtype))
        return DeviceTensor(self.shape, self.dtype, "cpu", self.log)

    def to(self, device=None, *, dtype=None, non_blocking=False):
        target_device, target_dtype = device or self.device, dtype or self.dtype
        if (target_device, target_dtype) == (self.device, self.dtype):
            return self
        self.log.append(("to", self.device, target_device, self.dtype, target_dtype))
        return DeviceTensor(self.shape, target_dtype, target_device, self.log)


def function(source, name, namespace):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<actual_function_source>", "exec"), namespace)
    return namespace[name]


def main():
    began = time.monotonic()
    inverse = json.loads((HERE / (PREFIX + "inverse-v1.json")).read_text())
    for label in ("candidate", "installer"):
        record = inverse[label]
        old = Path(record["source"]).read_text()
        check(hashlib.sha256(old.encode()).hexdigest() == record["source_sha256"], label + " actual source pin")
        new = (HERE / (PREFIX + label + "-v1.py")).read_text()
        restored = new
        for seam in reversed(record["seams"]):
            check(restored.count(seam["after"]) == 1, label + " unique inverse seam")
            restored = restored.replace(seam["after"], seam["before"], 1)
        check(restored == old, label + " complete source inverse")
        compile(new, label, "exec")
    candidate = (HERE / (PREFIX + "candidate-v1.py")).read_text()
    tree = ast.parse(candidate)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    check(not any(isinstance(n.func, ast.Attribute) and n.func.attr == "cpu" for n in calls),
          "candidate contains no CPU tensor copy")
    check("device=query_device" in candidate and "device=key_device" in candidate and "device=value_device" in candidate,
          "accumulators follow actual unpacked saved input devices")
    check("del query, key, value" in candidate and "gradients = _return_gradients(" in candidate,
          "saved inputs released before unchanged return helper")

    worker = load(HERE / (PREFIX + "worker-v1.py"), "readonly_resident_worker")
    check(worker._inverse == worker._source, "worker complete rendered inverse")
    inspect.signature(worker.admission).bind(Path("held.json"), Path("held-output"), prepared_job={})
    inspect.signature(worker.owned_backend).bind(object(), "cpu")
    check(True, "actual worker preflight and backend signatures bind")
    selected = []
    prior_load = worker.original.original_load
    worker.backends.clear()
    try:
        worker.original.original_load = lambda path, name: (selected.append(str(path)) or SimpleNamespace(
            create=lambda native, heads: SimpleNamespace(heads=heads)))
        for stage in ("cpu", "gpu"):
            backend = worker.owned_backend(object(), stage)
            check(backend.heads == 32 and backend._accumulator_device == "gpu"
                  and backend._gradient_return_stage == stage, "truthful backend stage " + stage)
        check(selected == [str(worker.ORIGINAL_CANDIDATE), str(worker.CANDIDATE)],
              "actual backend selects current G control and new candidate")
    finally:
        worker.original.original_load = prior_load
        worker.backends.clear()
    sm120 = load(HERE / (PREFIX + "worker-sm120-v1.py"), "readonly_resident_worker_SM120")
    check(all(record["whole_inverse"] for record in sm120.CARD_INVERSES.values()),
          "actual SM120 complete runner and queue card inverses")
    check(sm120.namespace["PREP"] == sm120.PREP and sm120.namespace["AP"] == sm120.AP,
          "SM120 admission function globals use actual SM120 paths")
    inspect.signature(sm120.admission).bind(Path("held.json"), Path("held-output"), prepared_job={})
    try:
        sm120.SM89_gate({"root_source_admission": {}})
    except KeyError:
        check(True, "SM120 rejects absent fresh SM89 prerequisite")
    else:
        check(False, "SM120 rejects absent fresh SM89 prerequisite")

    native = ROOT / "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py"
    returned = function(native.read_text(), "_return_gradients", {})
    for heads, dim in ((16, 256), (4, 512)):
        log = []
        tensors = [DeviceTensor((1, 32, 1924, dim), "BF16", "cuda:0", log),
                   DeviceTensor((1, heads, 1924, dim), "F32", "cuda:0", log),
                   DeviceTensor((1, heads, 1924, dim), "F32", "cuda:0", log)]
        result = returned(*tensors, "cuda:0", "cuda:0", "cuda:0", "BF16", "BF16")
        check(result[0] is tensors[0] and all(x.device == "cuda:0" and x.dtype == "BF16" for x in result),
              "actual return helper CUDA device/dtype " + str(heads))
        check([x.shape for x in result] == [x.shape for x in tensors]
              and all("cpu" not in entry for entry in log), "return shapes preserved without CPU " + str(heads))
        check(len(log) == 2, "only two final K/V dtype casts " + str(heads))

    # Execute the actual saved-tensor hook constructor with descriptors, not Torch.
    graph = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/torch/autograd/graph.py"
    node = next(n for n in ast.parse(graph.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "save_on_cpu")
    class SavedHooks:
        def __init__(self, pack, unpack):
            self.pack, self.unpack = pack, unpack
    namespace = {"saved_tensors_hooks": SavedHooks, "torch": SimpleNamespace(
        Tensor=DeviceTensor, device=str, cuda=SimpleNamespace()), "__name__": "actual_hook_descriptor_proof"}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<actual_Torch_saved_hook_constructor>", "exec"), namespace)
    scope = namespace["save_on_cpu"](pin_memory=False)
    tensor = DeviceTensor((1, 32, 1924, 512), "BF16", "cuda:3", [])
    packed = scope.pack(tensor)
    unpacked = scope.unpack(packed)
    check(packed[0] == "cuda:3" and packed[1].device == "cpu" and unpacked.device == "cuda:3",
          "actual save_on_cpu remembers and restores CUDA input device")
    check(unpacked.shape == tensor.shape and unpacked.dtype == tensor.dtype,
          "actual saved hook shape/dtype contract")

    # Analytical finite FP32->BF16 RNE policy sentinels; no actual CPU/GPU cast claim.
    def bf16_rne(bits):
        check(bits & 0x7f800000 != 0x7f800000, "finite sentinel")
        return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff
    for bits, expected in ((0, 0), (0x80000000, 0x8000), (1, 0), (0x80000001, 0x8000),
                           (0x8000, 0), (0x8001, 1), (0x10000, 1), (0x80010000, 0x8001),
                           (0x3f808000, 0x3f80), (0x3f818000, 0x3f82)):
        check(bf16_rne(bits) == expected, "analytical BF16 signedzero/subnormal/tie sentinel " + hex(bits))

    g = load(HERE / "sft31-current-GPU-accum-original6-resume-20261010-entry-v1.py", "readonly_G_entry")
    prep = json.loads((HERE / "sft31-current-GPU-accum-original6-resume-20261010-preparation-v1.json").read_text())
    training = g.training_source(Path(prep["selected_worker_snapshot"]).read_text(), "candidate")
    check(hashlib.sha256(training.encode()).hexdigest() == inverse["training_body_sha256_unchanged"],
          "actual original6 tensor body stays byte-exact")
    check('dist.init_process_group("nccl"' in training and "torch.device(\"cuda\", rank)" in training,
          "actual CUDA input and NCCL process-group route")
    check(not any(name.split(".")[0] in {"torch", "numpy", "transformers", "safetensors"} for name in sys.modules),
          "no framework imported")
    return {"schema": "GPU_resident_backward_source_device_proof_v1", "passed": True,
            "checks": CHECKS, "CPU_seconds": time.monotonic() - began,
            "training_body_sha256": hashlib.sha256(training.encode()).hexdigest(),
            "actual_admission_executed": False, "actual_CUDA_eligible": False, "tensor_payload_bytes_read": 0,
            "limits": ["Descriptor tests prove API/source routing, not CUDA cast values or full-model fit.",
                       "Analytical rounding sentinels are not actual CPU-versus-CUDA conversion evidence.",
                       "Current activation offload and validation copies remain; all qualification held."],
            "qualification": {key: False for key in ("numerical", "pilot", "performance", "sustained", "hardware_limit")}}


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    print(json.dumps(main(), indent=2))
