"""Small, fail-closed resident witness for the pinned Gemma 4 QAT PP3 base.

This does not hash all resident weights. It compares two unquantized layer
norms and a packed layer's shape metadata on each PP stage with exact local
safetensors slices. The Marlin representation is inspected, not equated with
the checkpoint's pre-repack packed bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import time

import torch


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
WEIGHTS = CHECKPOINT / "model.safetensors"
EXPECTED_WEIGHT_SHA256 = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
EXPECTED_WEIGHT_SIZE = 23_265_352_448
EXPECTED_CONFIG_SHA256 = "b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2"
VLLM_PINS = {
    "model_executor/layers/layernorm.py": "4126258bf85aa3af54c78cfbf2a0f32000491e42be37661f2d1ac9f0beea00f3",
    "model_executor/parameter.py": "ff6054fbd19ec932c548d562c6f4cc4506383b71cbe411fcfd554c8b1d87b510",
    "model_executor/model_loader/base_loader.py": "5291c330c4ed5634a9ea1d535364c26162b60251aa2af03fd409b88c34d836e2",
    "model_executor/models/gemma4_mm.py": "ee77a4f9884524e35219e8230a65f73eef675f2a23540cb267a25bf7029ea9b7",
    "model_executor/models/gemma4.py": "16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3",
    "model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py": "2a96b958000f6340756f9003d9fa5a7f743c71b76558f7e153dcbad4ab077240",
    "model_executor/kernels/linear/mixed_precision/marlin.py": "fef6ff0c4a945809bdc09c2bf684c0dceb7080d40f309fbc0535a94b992dc700",
}
VLLM_ROOT = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def check_small_source_pins(vllm_root: Path) -> dict[str, str]:
    if vllm_root.resolve() != VLLM_ROOT.resolve():
        raise ValueError("vLLM source root differs")
    if _sha((CHECKPOINT / "config.json").read_bytes()) != EXPECTED_CONFIG_SHA256:
        raise ValueError("checkpoint config changed")
    observed = {}
    for relative, expected in VLLM_PINS.items():
        digest = _sha((vllm_root / relative).read_bytes())
        if digest != expected:
            raise ValueError(f"installed vLLM source changed: {relative}")
        observed[relative] = digest
    return observed


def selected_safetensors(path: Path, names: tuple[str, ...]) -> tuple[dict, dict]:
    """Read only header and named small slices; never scan/copy whole weights."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if before.st_size != EXPECTED_WEIGHT_SIZE or not stat.S_ISREG(before.st_mode):
            raise ValueError("checkpoint file size/type changed")
        prefix = os.pread(fd, 8, 0)
        if len(prefix) != 8:
            raise ValueError("safetensors header missing")
        header_len = struct.unpack("<Q", prefix)[0]
        if not 0 < header_len <= 1_048_576:
            raise ValueError("safetensors header bound exceeded")
        header_raw = os.pread(fd, header_len, 8)
        if len(header_raw) != header_len:
            raise ValueError("safetensors header truncated")
        header = json.loads(header_raw)
        slices = {}
        for name in names:
            item = header.get(name)
            if not isinstance(item, dict):
                raise ValueError(f"checkpoint tensor missing: {name}")
            start, end = item["data_offsets"]
            if not (isinstance(start, int) and isinstance(end, int) and
                    0 <= start < end and end - start <= 16_384 and
                    end + 8 + header_len <= before.st_size):
                raise ValueError(f"checkpoint tensor slice invalid: {name}")
            raw = os.pread(fd, end - start, 8 + header_len + start)
            if len(raw) != end - start:
                raise ValueError(f"checkpoint tensor slice truncated: {name}")
            slices[name] = {"dtype": item["dtype"], "shape": item["shape"],
                            "sha256": _sha(raw), "bytes": raw}
        after = os.fstat(fd)
        identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        if identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("checkpoint changed during selected reads")
        return {"path": str(path.resolve()), "device": before.st_dev,
                "inode": before.st_ino, "size_bytes": before.st_size,
                "mtime_ns": before.st_mtime_ns, "header_sha256": _sha(header_raw),
                "recorded_full_sha256": EXPECTED_WEIGHT_SHA256,
                "full_sha256_recomputed_in_worker": False}, slices
    finally:
        os.close(fd)


def _bytes(tensor: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...],
           require_cuda: bool) -> bytes:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype or tuple(tensor.shape) != shape:
        raise ValueError("resident tensor dtype/shape differs")
    if require_cuda and tensor.device.type != "cuda":
        raise ValueError("resident tensor is not on GPU")
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _bounded_sample(tensor: torch.Tensor) -> dict:
    """Sample fixed byte ranges without copying an entire packed matrix."""
    if not isinstance(tensor, torch.Tensor) or not tensor.is_contiguous():
        raise ValueError("quant sample tensor is not contiguous")
    flat = tensor.detach().view(torch.uint8).flatten()
    length = flat.numel()
    if length == 0:
        raise ValueError("quant sample tensor is empty")
    offsets = sorted({0, max(0, length // 2 - 512), max(0, length - 1024)})
    chunks = [flat[offset: min(offset + 1024, length)].cpu().numpy().tobytes()
              for offset in offsets]
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "byte_length": length, "offsets": offsets,
            "sample_sha256": _sha(b"".join(chunks))}


def _class(obj: object) -> str:
    cls = type(obj)
    return f"{cls.__module__}.{cls.__name__}"


class ResidentGuardError(ValueError):
    def __init__(self, guard: str, expected: str, observed: str):
        self.guard = guard
        self.expected = expected
        self.observed = observed
        super().__init__(f"{guard} differs: expected {expected}; observed {observed}")


def _require_class(guard: str, obj: object, expected: str) -> None:
    observed = _class(obj)
    if observed != expected:
        raise ResidentGuardError(guard, expected, observed)


def capture_base_resident(runner: object, *, pp_rank: int, vllm_root: Path,
                          require_cuda: bool = True) -> dict:
    """Call after V2 GPUModelRunner.load_model, once on every PP worker.

    The caller must separately verify the full checkpoint digest once per
    immutable launch, and bind these receipts to the live cgroup/GPU workers.
    """
    cfg = runner.vllm_config
    model_cfg = cfg.model_config
    if (Path(model_cfg.model).resolve() != CHECKPOINT.resolve() or
            cfg.parallel_config.pipeline_parallel_size != 3 or
            cfg.parallel_config.tensor_parallel_size != 1 or
            model_cfg.max_model_len != 32_768 or
            cfg.lora_config is None or cfg.lora_config.max_lora_rank != 32 or
            cfg.load_config.load_format not in ("auto", "safetensors")):
        raise ValueError("QAT PP3/rank32 service configuration differs")
    hf = model_cfg.hf_config
    if (getattr(hf, "architectures", None) != ["Gemma4ForConditionalGeneration"] or
            getattr(hf, "model_type", None) != "gemma4" or
            getattr(hf, "quantization_config", {}).get("format") != "pack-quantized"):
        raise ValueError("Gemma4 QAT HF configuration differs")
    model = runner.model
    _require_class("outer_model_class", model,
                   "vllm.model_executor.models.gemma4_mm.Gemma4ForConditionalGeneration")
    language_model = model.language_model
    _require_class("language_model_class", language_model,
                   "vllm.model_executor.models.gemma4.Gemma4ForCausalLM")
    text_model = language_model.model
    _require_class("text_model_class", text_model,
                   "vllm.model_executor.models.gemma4.Gemma4Model")
    _require_class("quant_config_class", cfg.quant_config,
                   "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors.CompressedTensorsConfig")
    quant_name = cfg.quant_config.get_name()
    if quant_name != "compressed-tensors":
        raise ResidentGuardError("quant_config_name", "compressed-tensors", str(quant_name))
    if not hasattr(runner, "lora_manager") or runner.lora_manager.list_adapters():
        raise ValueError("base-policy witness requires no loaded LoRA adapter")
    if pp_rank not in (0, 1, 2) or (text_model.start_layer, text_model.end_layer) != (
            20 * pp_rank, 20 * (pp_rank + 1)):
        raise ValueError("resident PP partition differs")
    if len(text_model.layers) != 60:
        raise ValueError("resident text-layer layout differs")
    source_pins = check_small_source_pins(vllm_root)
    layer_index = text_model.start_layer
    layer = text_model.layers[layer_index]
    prefix = f"model.language_model.layers.{layer_index}."
    names = (prefix + "input_layernorm.weight",
             prefix + "post_attention_layernorm.weight",
             prefix + "self_attn.o_proj.weight_shape")
    source, selected = selected_safetensors(WEIGHTS, names)
    tensors = (layer.input_layernorm.weight,
               layer.post_attention_layernorm.weight,
               getattr(layer.self_attn.o_proj, "base_layer", layer.self_attn.o_proj).weight_shape)
    expected = (("BF16", torch.bfloat16, (5376,)),
                ("BF16", torch.bfloat16, (5376,)),
                ("I64", torch.int64, (2,)))
    fingerprints = []
    for index, (name, tensor, (source_dtype, torch_dtype, shape)) in enumerate(
            zip(names, tensors, expected, strict=True)):
        item = selected[name]
        if item["dtype"] != source_dtype or item["shape"] != list(shape):
            raise ValueError(f"source tensor metadata differs: {name}")
        expected_flag = index < 2  # RMSNorm nn.Parameter=True; BasevLLMParameter=False.
        if tensor.requires_grad is not expected_flag:
            raise ValueError(f"selected serving parameter flag differs: {name}")
        raw = _bytes(tensor, torch_dtype, shape, require_cuda)
        if raw != item["bytes"]:
            raise ValueError(f"resident tensor bytes differ: {name}")
        fingerprints.append({"source_name": name, "resident_name": name.replace(
            "model.language_model.", "language_model.model."), "dtype": source_dtype,
            "shape": list(shape), "sha256": _sha(raw), "byte_equal": True,
            "requires_grad": tensor.requires_grad})
    projection = getattr(layer.self_attn.o_proj, "base_layer", layer.self_attn.o_proj)
    scheme = projection.scheme
    if (_class(projection.quant_method) !=
            "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors.CompressedTensorsLinearMethod" or
            _class(scheme) !=
            "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16.CompressedTensorsWNA16" or
            _class(scheme.kernel) !=
            "vllm.model_executor.kernels.linear.mixed_precision.marlin.MarlinLinearKernel" or
            scheme.num_bits != 4 or scheme.group_size != 32 or not scheme.symmetric or
            projection.weight_packed.dtype != torch.int32 or
            projection.weight_scale.dtype != torch.bfloat16 or
            projection.weight_packed.requires_grad or projection.weight_scale.requires_grad or
            projection.weight_shape.requires_grad or
            projection.weight_packed.numel() == 0 or projection.weight_scale.numel() == 0 or
            (require_cuda and (projection.weight_packed.device.type != "cuda" or
                               projection.weight_scale.device.type != "cuda"))):
        raise ValueError("resident compressed W4A16 Marlin representation differs")
    return {"schema_version": 1, "level": "selected_resident_bytes_and_quant_structure",
            "pid": os.getpid(), "time_ns": time.time_ns(),
            "invocation_id": os.environ.get("INVOCATION_ID"),
            "policy_version": "base", "lora_rank_capacity": 32, "max_model_len": 32768,
            "loaded_lora_adapter_ids": [], "actual_request_lora_checked": False,
            "model_class": _class(model), "language_model_class": _class(language_model),
            "text_model_class": _class(text_model),
            "quant_config_class": _class(cfg.quant_config),
            "quant_config_name": quant_name, "pp_rank": pp_rank,
            "pp_layers": [text_model.start_layer, text_model.end_layer],
            "quant_method": _class(projection.quant_method),
            "quant_scheme": _class(scheme), "quant_kernel": _class(scheme.kernel),
            "packed_dtype": str(projection.weight_packed.dtype),
            "packed_shape": list(projection.weight_packed.shape),
            "scale_dtype": str(projection.weight_scale.dtype),
            "scale_shape": list(projection.weight_scale.shape),
            "packed_requires_grad": projection.weight_packed.requires_grad,
            "scale_requires_grad": projection.weight_scale.requires_grad,
            "weight_shape_requires_grad": projection.weight_shape.requires_grad,
            "quant_samples": {"packed": _bounded_sample(projection.weight_packed),
                              "scale": _bounded_sample(projection.weight_scale)},
            "checkpoint": source, "selected_tensors": fingerprints,
            "installed_source_sha256": source_pins,
            "full_resident_weight_equivalence_verified": False}


def capture_after_request(runner: object, *, pp_rank: int, before: dict,
                          vllm_root: Path, require_cuda: bool = True) -> dict:
    """Re-read selected live tensors after the same native request finishes."""
    now = capture_base_resident(runner, pp_rank=pp_rank, vllm_root=vllm_root,
                                require_cuda=require_cuda)
    comparable = ("max_model_len", "policy_version", "lora_rank_capacity", "loaded_lora_adapter_ids",
                  "model_class", "language_model_class", "text_model_class",
                  "quant_config_class", "quant_config_name", "pp_rank", "pp_layers",
                  "quant_method", "quant_scheme", "quant_kernel", "packed_dtype",
                  "packed_shape", "scale_dtype", "scale_shape", "packed_requires_grad",
                  "scale_requires_grad", "weight_shape_requires_grad", "quant_samples",
                  "checkpoint", "selected_tensors", "installed_source_sha256")
    for name in comparable:
        if now.get(name) != before.get(name):
            raise ValueError(f"post-request selected base identity differs: {name}")
    return {"selected_tensors": now["selected_tensors"],
            "quant_samples": now["quant_samples"],
            "selected_base_identity_unchanged": True}


def require_base_request(req: object) -> None:
    """Bind a first-call policy request to the zero-adapter identity arm."""
    if getattr(req, "lora_request", object()) is not None:
        raise ValueError("base-policy request has a LoRA adapter")


def write_receipt(directory: Path, pp_rank: int, record: dict) -> Path:
    if pp_rank not in (0, 1, 2):
        raise ValueError("invalid PP rank")
    path = directory / f"resident-pp{pp_rank}-{os.getpid()}.json"
    data = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        if os.write(fd, data) != len(data):
            raise OSError("short resident receipt write")
        os.fsync(fd)
    finally:
        os.close(fd)
    return path
