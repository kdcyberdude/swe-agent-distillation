"""Default-off, two real decoder layers: FSDP/checkpoint/owner integration gate.

Control and candidate use fresh six-rank processes. This tests a subset-topology
adapter, not the draft's full60-layer loader or a training speed/quality claim.
"""
import argparse
import ast
from datetime import timedelta
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import weakref

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
ADAPTERS = ROOT / "grpo_workstation_lab/adapters"
PLAN = HERE / "sft31-layer-owner-checkpoint-probe-v1-plan.json"
OWNER = HERE / "sft31_layer_backward_owner_v1.draft.py"
NATIVE = HERE / "sft31-layer-backward-native-v1.draft.py"
LAYERS = (4, 5)  # Consecutive sliding/full, including full attention K=V.
LENGTHS = ([1023, 1024, 1025, 1031, 2049, 2053],
           [1037, 1025, 1024, 2047, 2051, 1023])
TOLERANCE = {"output_relative_l2": .002, "gradient_relative_l2": .005,
             "cosine_min": .99998, "max_error_over_reference_rms_max": .05}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False); stream.write("\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_module(name, path, logical_file=None):
    if logical_file is not None:
        from types import ModuleType
        module = ModuleType(name)
        module.__file__ = str(logical_file)
        sys.modules[name] = module
        exec(compile(Path(path).read_text(), str(path), "exec"), module.__dict__)
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tensor_summary(candidate, reference, kind):
    import torch
    require(candidate.shape == reference.shape and candidate.dtype == reference.dtype, "Tensor identity changed")
    require(torch.isfinite(candidate).all() and torch.isfinite(reference).all(), "Nonfinite result")
    a, b = candidate.double().reshape(-1), reference.double().reshape(-1)
    delta, norm = a - b, b.norm().item()
    require(norm > 0 and a.norm().item() > 0, "Zero result/gradient")
    relative = delta.norm().item() / norm
    cosine = torch.dot(a, b).item() / (a.norm().item() * norm)
    rms = norm / math.sqrt(b.numel())
    max_abs = delta.abs().max().item()
    tolerance = TOLERANCE["output_relative_l2" if kind == "output" else "gradient_relative_l2"]
    return {"relative_l2": relative, "cosine": cosine, "reference_rms": rms,
            "max_abs": max_abs, "max_error_over_reference_rms": max_abs / rms,
            "absolute_error_p99_strided_sample": torch.quantile(delta.abs()[::max(1, math.ceil(delta.numel() / 65536))], .99).item(),
            "p99_sample_limit": 65536,
            "raw_bytes_exact": torch.equal(candidate.view(torch.uint8), reference.view(torch.uint8)),
            "unequal_elements": int(candidate.ne(reference).sum()),
            "numerically_qualified": relative <= tolerance and cosine >= TOLERANCE["cosine_min"]
                and max_abs / rms <= TOLERANCE["max_error_over_reference_rms_max"],
            "shape": list(reference.shape), "dtype": str(reference.dtype), "kind": kind}


def subset_owner(helper, policy, events):
    """Only topology/count adaptation; gather, hook, managed math are inherited."""
    import torch
    from torch.distributed.tensor import DTensor, Shard

    class TwoLayerOwner(helper.LayerOwner):
        def __init__(self):
            self.layers = list(policy.text_model.layers)
            require(len(self.layers) == 2, "Two consecutive decoder layers required")
            self.entries = {index: [] for index in LAYERS}
            self.current, self.full, self.expected = None, {}, None
            self.cursor, self.phase, self.observations, self.handles = 0, "idle", [], []
            self.device = torch.device("cuda", torch.cuda.current_device())
            self.compute_stream = torch.cuda.current_stream().cuda_stream
            for module in policy.modules():
                if hasattr(module, "_actor_native_marlin_spec"):
                    spec, weight = module._actor_native_marlin_spec, module.weight
                    require(isinstance(weight, DTensor) and weight.placements == (Shard(0),)
                            and not weight.requires_grad and not weight.is_meta
                            and weight.dtype == torch.bfloat16 and tuple(weight.shape) == tuple(spec["shape"]),
                            "Ignored frozen projection identity/DTensor changed")
                    self.entries[spec["layer"]].append((spec["stem"], module, weight._version))
            require([len(self.entries[i]) for i in LAYERS] == [7, 6], "Actual sliding/full projection count differs")
            for local, layer in enumerate(LAYERS):
                entries = self.entries[layer]
                entries.sort(key=lambda item: item[0])
                self.handles.append(self.layers[local].register_forward_hook(self._output_hook(layer)))

        def begin_backward_step(self):
            super().begin_backward_step()
            self.expected = list(reversed(LAYERS))

        def acquire(self, layer):
            events.append({"event": "owner_acquire", "layer": layer, "cursor": self.cursor})
            super().acquire(layer)

        def release(self):
            refs = [weakref.ref(t) for t in self.full.values()]
            layer = self.current
            super().release()
            require(not any(ref() is not None for ref in refs), "Dense owner tensor survives release")
            if layer is not None:
                events.append({"event": "owner_release", "layer": layer, "live_dense_python_aliases": 0})

        def end_backward_step(self):
            require(self.phase == "training" and self.cursor == 2 and self.current == LAYERS[0], "Subset backward order incomplete")
            self.release()
            self.phase, self.expected = "idle", None

    return TwoLayerOwner()


def build_policy(mode, mesh, events):
    import torch
    from torch import nn
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor, distribute_tensor
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    import qat_bf16_recomputed_policy_v25 as factory
    import resum_training as resum

    full = factory.make_policy(BASE)
    full.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    helper = load_module("sft31_owner_subset_source", OWNER)
    all_ignored = helper.prepare_ignored_projection_shards(full, mesh) if mode == "candidate" else set()

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.text_model = nn.Module()
            self.text_model.layers = nn.ModuleList([full.text_model.layers[index] for index in LAYERS])
            self.config = full.text_model.config

        def forward(self, inputs, positions, rotary, mask):
            from collections import UserDict
            shared = UserDict()
            for layer in self.text_model.layers:
                kind = layer.self_attn.layer_type
                inputs = layer(inputs, shared_kv_states=shared, position_embeddings=rotary[kind],
                               attention_mask=mask[kind], position_ids=positions, past_key_values=None)
            return inputs

    policy = Policy()
    ignored = {m.weight for m in policy.modules() if hasattr(m, "_actor_native_marlin_spec")} if mode == "candidate" else set()
    require(ignored.issubset(all_ignored), "Ignored subset does not retain real converter Parameter identities")
    del all_ignored, full
    for layer in policy.text_model.layers:
        fully_shard(layer, mesh=mesh, ignored_params=ignored)
    fully_shard(policy, mesh=mesh, ignored_params=ignored)
    scheme = QuantizationConfig.model_validate(read(BASE / "config.json")["quantization_config"]).config_groups["group_0"]
    generator = torch.Generator(device="cpu").manual_seed(7)
    loaded = {}
    with safe_open(BASE / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        for name, target in policy.state_dict().items():
            source = resum.checkpoint_key(name)
            if source is not None:
                for local, actual in enumerate(LAYERS):
                    prefix = f"model.language_model.layers.{local}."
                    if source.startswith(prefix):
                        source = f"model.language_model.layers.{actual}." + source[len(prefix):]
                        break
            if source is None:
                require(name.endswith(("lora_A.weight", "lora_B.weight")), "Unexpected noncheckpoint state")
                value = torch.randn(tuple(target.shape), generator=generator, dtype=torch.float32) * .005
            elif source in keys:
                value = checkpoint.get_tensor(source)
            else:
                stem = source.removesuffix(".weight")
                packed = {key: checkpoint.get_tensor(stem + "." + key)
                          for key in ("weight_packed", "weight_scale", "weight_shape")}
                value = PackedQuantizationCompressor.decompress(packed, scheme)["weight"]
                del packed
            require(tuple(value.shape) == tuple(target.shape), "Two-layer checkpoint shape changed: " + name)
            value = value.to(dtype=torch.bfloat16)
            loaded[name] = distribute_tensor(value, target.device_mesh, target.placements) \
                if isinstance(target, DTensor) else value.to(device="cuda")
            loaded[name].requires_grad_(target.requires_grad)
            del value
    policy.load_state_dict(loaded, strict=True, assign=True)
    del loaded
    require(all(not p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters())
            and all(not b.is_meta for b in policy.buffers()), "Subset loading left meta or non-BF16 state")
    require(all("lora_" in name for name, p in policy.named_parameters() if p.requires_grad), "Frozen objective boundary changed")
    owner = subset_owner(helper, policy, events) if mode == "candidate" else None
    if owner:
        import qat_actor_native_marlin_linear_v4 as native
        native.set_native_layer_backward_owner(owner)
    return policy.train(), owner


def rank_run(mode, output):
    # Boot evidence precedes framework imports, supporting bounded parent cleanup.
    import ctypes
    parent = os.getppid()
    require(parent > 1 and ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) == 0
            and os.getppid() == parent, "Parent-death signal failed")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    config = read(output / "config.json")
    require(world == 6 and os.environ["CUDA_VISIBLE_DEVICES"].split(",") == config["uuids"], "Require all six admitted training UUIDs")
    fields = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()
    write(output / f"rank{rank}.boot.json", {"token": config["token"], "rank": rank,
          "pid": os.getpid(), "pgid": os.getpgrp(), "proc_start_ticks": int(fields[19])})
    import torch
    import torch.distributed as dist
    from torch.distributed import init_device_mesh
    from safetensors.torch import save_file
    torch.set_num_threads(3); torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=torch.device("cuda", rank))
    sys.path[:0] = [str(ADAPTERS), str(ROOT / "benchmarks")]
    native = load_module("qat_actor_native_marlin_linear_v4", NATIVE,
                         logical_file=ADAPTERS / "qat_actor_native_marlin_linear_v4.py")
    native.disable_native_marlin_cpu_mirror()
    native.enable_native_marlin_cpu_input_layout_cache()
    events = []
    mesh = init_device_mesh("cuda", (6,))
    policy, owner = build_policy(mode, mesh, events)
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
    from transformers.masking_utils import create_sliding_window_causal_mask, create_causal_mask
    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
    rotary = Gemma4TextRotaryEmbedding(policy.config).to(device="cuda")
    setup_peak = torch.cuda.max_memory_allocated()
    require(setup_peak <= 5 * 1024**3, "Declared5GiB Torch setup peak exceeded")
    layer_ids = {id(layer): LAYERS[index] for index, layer in enumerate(policy.text_model.layers)}
    old_pre = FSDPState._pre_backward
    def pre_backward(state, *args, **kwargs):
        for module in state._modules:
            if id(module) in layer_ids:
                events.append({"event": "fsdp_pre_backward", "layer": layer_ids[id(module)]})
        return old_pre(state, *args, **kwargs)
    FSDPState._pre_backward = pre_backward
    metadata, phase = {}, ["forward"]
    hooks = torch.autograd.graph.saved_tensors_hooks
    old_init = hooks.__init__
    def audited_init(self, pack, unpack):
        def record(value, action):
            key = f"{phase[0]}:{action}:{type(value).__name__}:{tuple(value.shape)}:{value.dtype}:{value.device}"
            metadata[key] = metadata.get(key, 0) + 1
        def packed(value):
            record(value, "pack"); return pack(value)
        def unpacked(value):
            result = unpack(value); record(result, "unpack"); return result
        return old_init(self, packed, unpacked)
    hooks.__init__ = audited_init
    handles = [layer.register_forward_pre_hook(lambda module, args, i=i:
        events.append({"event": "decoder_forward", "layer": LAYERS[i], "phase": phase[0]})) for i, layer in enumerate(policy.text_model.layers)]
    results = []
    try:
        for case, lengths in enumerate(LENGTHS):
            for p in policy.parameters():
                p.grad = None
            tokens = lengths[rank]
            generator = torch.Generator(device="cpu").manual_seed(103 + rank + 100 * case)
            inputs = torch.randn((1, tokens, 5376), generator=generator).to(device="cuda", dtype=torch.bfloat16)
            inputs.requires_grad_(case == 0)
            incoming = (torch.randn((1, tokens, 5376), generator=generator) * .01).to(device="cuda", dtype=torch.bfloat16)
            positions = torch.arange(tokens, device="cuda").unsqueeze(0)
            pos = {kind: rotary(inputs, positions, kind) for kind in ("sliding_attention", "full_attention")}
            mask = {kind: function(config=policy.config, inputs_embeds=inputs, attention_mask=None,
                       past_key_values=None, position_ids=positions) for kind, function in
                       (("sliding_attention", create_sliding_window_causal_mask), ("full_attention", create_causal_mask))}
            initial = {name: p.to_local().detach().cpu().contiguous().clone() for name, p in policy.named_parameters() if p.requires_grad}
            require(all(t.ne(0).any() for name, t in initial.items() if "lora_B" in name), "LoRA B must be nonzero")
            initial_hash = hashlib.sha256(b"".join(name.encode() + t.view(torch.uint8).numpy().tobytes() for name, t in sorted(initial.items()))).hexdigest()
            del initial
            phase[0] = "forward"; start_event = len(events); metadata.clear()
            torch.cuda.synchronize(); dist.barrier(); torch.cuda.reset_peak_memory_stats()
            if owner:
                owner.begin_backward_step()
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                value = policy(inputs, positions, pos, mask)
            phase[0] = "backward"
            value.backward(incoming)
            if owner:
                owner.end_backward_step()
            torch.cuda.synchronize()
            require(torch.cuda.max_memory_allocated() <= 5 * 1024**3, "Declared5GiB Torch peak exceeded")
            tensors = {"output": value.detach().cpu().contiguous(),
                       **{name: p.grad.to_local().detach().cpu().contiguous() for name, p in policy.named_parameters() if p.requires_grad}}
            if inputs.requires_grad:
                tensors["input_vjp"] = inputs.grad.detach().cpu().contiguous()
            require(all(torch.isfinite(t).all() and t.ne(0).any() for t in tensors.values()), "Nonfinite/zero output or LoRA/input gradient")
            require(all("lora_" in name for name in tensors if name not in ("output", "input_vjp")), "Unexpected trainable gradient")
            save_file(tensors, str(output / f"rank{rank}.case{case}.safetensors"))
            case_events = events[start_event:]
            require(all(any(e["event"] == "decoder_forward" and e["layer"] == layer
                            and e["phase"] == "backward" for e in case_events) for layer in LAYERS),
                    "Both original decoder checkpoints must replay during backward")
            if owner:
                require(any(":pack:DTensor:" in key for key in metadata)
                        and any(":unpack:DTensor:" in key for key in metadata), "Saved DTensor slots were not exercised")
                order = [e["layer"] for e in case_events if e["event"] == "owner_acquire"]
                require(order == list(reversed(LAYERS)), "Owner gather count/order differs under unequal chunks")
                for cursor, layer in enumerate(reversed(LAYERS)):
                    acquire = next(i for i, e in enumerate(case_events) if e == {"event": "owner_acquire", "layer": layer, "cursor": cursor})
                    pre = next(i for i, e in enumerate(case_events) if e["event"] == "fsdp_pre_backward" and e["layer"] == layer)
                    require(acquire < pre, "Owner did not acquire before actual FSDP pre-backward")
                require(owner.phase == "idle" and owner.current is None and not owner.full, "Owner retained weights after backward")
            results.append({"case": case, "tokens": tokens, "token_chunks": math.ceil(tokens / 1024),
                "input_requires_grad": inputs.requires_grad, "initial_adapter_sha256": initial_hash,
                "events": case_events, "allocator_peak_bytes": torch.cuda.max_memory_allocated(),
                "saved_tensor_slots_by_phase_type_shape": dict(metadata), "owner_observations": list(owner.observations) if owner else None})
            del inputs, incoming, value, tensors, pos, mask
            gc.collect(); torch.cuda.empty_cache()
        write(output / f"rank{rank}.result.json", {"rank": rank, "mode": mode, "cases": results,
            "native_cache": native.cache_readout(), "torch": torch.__version__,
            "setup_allocator_peak_bytes": setup_peak,
            "scope": "Real consecutive checkpoint layers4 sliding/5 full K=V; synthetic VJP, no SFT objective/optimizer/performance claim",
            "executed_native_draft_sha256": sha(NATIVE),
            "source_sha256": {str(Path(m.__file__).resolve()): sha(m.__file__) for m in sys.modules.values()
                if getattr(m, "__file__", None) and Path(m.__file__).suffix == ".py"
                and Path(m.__file__).is_file()
                and Path(m.__file__).resolve().is_relative_to(ROOT)
                and not Path(m.__file__).resolve().is_relative_to(ROOT / "benchmarks/.venv")}})
    finally:
        hooks.__init__, FSDPState._pre_backward = old_init, old_pre
        for handle in handles:
            handle.remove()
        if owner:
            owner.abort()
        dist.destroy_process_group()


def controller(output):
    # Existing tested descriptor/process helpers create no CUDA contexts here.
    sys.path.insert(0, str(HERE))
    import pm_sft_controller_v1 as lifetime
    from gpu_queue import sample, LAB
    plan = read(PLAN)
    for path, expected in plan["source_sha256"].items():
        require(sha(path) == expected, "Probe source changed: " + path)
    checkpoint = BASE / "model.safetensors"
    identity = plan["checkpoint_identity"]
    stat = checkpoint.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == identity["stat"], "Checkpoint stat changed")
    with checkpoint.open("rb") as stream:
        count = int.from_bytes(stream.read(8), "little")
        require(0 < count <= 16 * 1024**2, "Unexpected checkpoint header size")
        require(hashlib.sha256(stream.read(count)).hexdigest() == identity["header_sha256"], "Checkpoint header changed")
    uuids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    require(uuids == list(lifetime.UUIDS), "Require canonical GPUs0–5, excluding GPU6")
    descriptors = lifetime.inherited_leases(LAB, uuids)
    cores = os.sched_getaffinity(0)
    require(0 < len(cores) <= 18, "Parent must admit at most18 cores")
    before = sample(LAB)
    require(not before["active_lab_jobs"] and all(all(p["type"] == "G" for p in g["owners"]) for g in before["gpus"].values()), "Foreign compute/lab owner")
    baseline = {i: before["gpus"][i]["memory_mib"] for i in range(6)}
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", plan)
    active, config, process = None, None, None
    started = time.monotonic(); peak_rss, peak_board_delta = 0, {i: 0 for i in range(6)}
    controller_pid = os.getpid()
    def stop(*_):
        raise InterruptedError("Probe controller interrupted")
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        for mode in ("control", "candidate"):
            active = output / mode; active.mkdir()
            config = {"token": secrets.token_hex(24), "uuids": uuids}
            write(active / "config.json", config)
            command = [str(ROOT / "benchmarks/.venv/bin/python"), "-m", "torch.distributed.run",
                "--standalone", "--nnodes=1", "--nproc-per-node=6", str(Path(__file__).resolve()),
                "--_rank", mode, "--output", str(active)]
            with (active / "log.txt").open("x") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=tuple(descriptors.values()), start_new_session=True,
                    preexec_fn=lambda: lifetime.child_caps(cores, controller_pid))
                while process.poll() is None:
                    require(time.monotonic() - started < 280, "Bounded280-second controller deadline")
                    pids = {process.pid}
                    for file in active.glob("rank*.boot.json"):
                        boot = read(file)
                        if boot["token"] == config["token"] and lifetime.descendant(boot["pid"], process.pid):
                            pids.add(boot["pid"])
                    rss = lifetime.process_usage(controller_pid, set(cores))[0] + sum(lifetime.process_usage(pid, set(cores))[0] for pid in pids)
                    peak_rss = max(peak_rss, rss)
                    require(rss <= 48 * 1024**3, "Aggregate native process RSS exceeded48GiB")
                    current = sample(LAB)
                    require(not current["active_lab_jobs"], "Lab operation became active")
                    for index in range(6):
                        gpu = current["gpus"][index]
                        require(all(owner["type"] == "G" or owner["pid"] in pids for owner in gpu["owners"]), "Unexpected compute GPU owner")
                        delta = gpu["memory_mib"] - baseline[index]
                        peak_board_delta[index] = max(peak_board_delta[index], delta)
                        require(delta <= 8192, "PerGPU NVML increment exceeded8GiB")
                    time.sleep(.5)
                require(process.returncode == 0, "Fresh rank group failed: " + mode)
                # Verify native child sessions have exited before the next group.
                lifetime.stop_rank_groups(active, config, process.pid)
        from safetensors.torch import load_file
        comparisons = []
        for rank in range(6):
            require(time.monotonic() - started < 280, "Bounded280-second comparison deadline")
            a, b = [read(output / mode / f"rank{rank}.result.json") for mode in ("control", "candidate")]
            for case in range(2):
                require(a["cases"][case]["initial_adapter_sha256"] == b["cases"][case]["initial_adapter_sha256"], "Common adapter state changed")
                reference, candidate = [load_file(str(output / mode / f"rank{rank}.case{case}.safetensors")) for mode in ("control", "candidate")]
                require(reference.keys() == candidate.keys(), "Missing/extra VJP result")
                metrics = {name: tensor_summary(candidate[name], reference[name], "output" if name == "output" else "gradient") for name in reference}
                comparisons.append({"rank": rank, "case": case, "metrics": metrics,
                    "numerically_qualified": all(row["numerically_qualified"] for row in metrics.values())})
        write(output / "comparison.json", {"schema": "sft31_two_layer_owner_checkpoint_gate_v1",
            "tolerances_predeclared": TOLERANCE, "comparisons": comparisons,
            "numerically_qualified": all(row["numerically_qualified"] for row in comparisons),
            "scope": "Subset FSDP/checkpoint math/order gate only; full60-layer loader, SFT quality and performance remain unqualified",
            "elapsed_seconds_diagnostic_only": time.monotonic() - started, "peak_summed_native_rss_bytes": peak_rss,
            "peak_board_increment_mib": peak_board_delta, "diagnostic_timing": True})
    finally:
        if process and process.poll() is None:
            lifetime.stop_rank_groups(active, config, process.pid)
            lifetime.stop(process)


def cpu_check(output):
    import resource
    import torch
    torch.set_num_threads(2)
    helper = load_module("owner_cpu_layout_only", OWNER)
    descriptors = [("odd", 13, 8), ("tail", 7, 4)]
    dense = {stem: torch.arange(n * k).reshape(n, k).to(torch.bfloat16) for stem, n, k in descriptors}
    rows = []
    for rank in range(6):
        pieces = []
        for stem, n, k in descriptors:
            width = math.ceil(n / 6)
            piece = torch.zeros(width, k, dtype=torch.bfloat16)
            local = dense[stem][rank * width:(rank + 1) * width]
            piece[:len(local)].copy_(local); pieces.append(piece.flatten())
        rows.append(torch.cat(pieces))
    unpacked = helper.unpack_projection_batch(torch.cat(rows), descriptors)
    require(all(torch.equal(value.view(torch.uint8), unpacked[name].view(torch.uint8)) for name, value in dense.items()), "Rank-major padding layout changed")
    sample = torch.tensor([1., 2., 3.], dtype=torch.bfloat16)
    require(tensor_summary(sample, sample, "gradient")["numerically_qualified"], "Exact metric gate failed")
    require(not tensor_summary(sample * 1.5, sample, "gradient")["numerically_qualified"], "Large gradient difference admitted")
    require(len(set(math.ceil(t / 1024) for t in LENGTHS[0])) == 3, "Unequal rank chunk cases missing")
    # Exercise the harness's common-state/incoming-VJP assumption with nonzero B,
    # non-reentrant replay and the same saved-tensor offload mode, all on CPU.
    from torch.utils.checkpoint import checkpoint
    gen = torch.Generator().manual_seed(7)
    weights = [torch.randn(shape, generator=gen) * .005 for shape in ((4, 8), (6, 4))]
    x = torch.randn((5, 8), generator=gen)
    incoming = torch.randn((5, 6), generator=gen)
    gradients = []
    for replay in (False, True):
        a, b, inputs = [value.clone().requires_grad_() for value in (*weights, x)]
        def forward(value):
            return value.matmul(a.T).matmul(b.T)
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            result = checkpoint(forward, inputs, use_reentrant=False) if replay else forward(inputs)
        result.backward(incoming)
        gradients.append([value.grad for value in (a, b, inputs)])
    require(all(torch.equal(a, b) and a.ne(0).any() for a, b in zip(*gradients)), "Common nonzero LoRA/checkpoint VJP control failed")
    sys.path[:0] = [str(ADAPTERS), str(ROOT / "benchmarks")]
    load_module("qat_actor_native_marlin_linear_v4", NATIVE,
                logical_file=ADAPTERS / "qat_actor_native_marlin_linear_v4.py")
    import qat_bf16_recomputed_policy_v25 as factory
    policy = factory.make_policy(BASE)
    policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = [policy.text_model.layers[i] for i in LAYERS]
    require([l.self_attn.layer_type for l in layers] == ["sliding_attention", "full_attention"]
            and layers[1].self_attn.v_proj is None and all(l.gradient_checkpointing for l in layers), "Real sliding/full checkpoint topology changed")
    require([sum(hasattr(m, "_actor_native_marlin_spec") for m in l.modules()) for l in layers] == [7, 6], "Actual managed projection topology changed")
    local_sources = {str(Path(m.__file__).resolve()): sha(m.__file__) for m in sys.modules.values()
        if getattr(m, "__file__", None) and Path(m.__file__).suffix == ".py"
        and Path(m.__file__).is_file()
        and Path(m.__file__).resolve().is_relative_to(ROOT)
        and not Path(m.__file__).resolve().is_relative_to(ROOT / "benchmarks/.venv")}
    tree = ast.parse(Path(__file__).read_text())
    require(all(isinstance(n, (ast.Import, ast.ImportFrom)) or not isinstance(n, ast.Expr)
                or isinstance(n.value, ast.Constant) for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.Assign, ast.If))), "Unexpected top-level GPU work")
    require(not torch.cuda.is_initialized(), "CPU checks created CUDA context")
    report = {"status": "CPU_CHECKS_PASS_GPU_UNQUALIFIED", "tests": ["Actual draft rank-major uneven BF16 unpack",
        "Exact metric accepted/large numerical change rejected", "1/2/3 unequal chunk schedule", "No top-level GPU calls"],
        "additional_tests": ["Nonzero LoRA A/B and input VJP exact with CPU non-reentrant checkpoint/save_on_cpu",
            "Original meta factory layers4 sliding/5 full K=V, original7/6projection counts and checkpoint enablement"],
        "cuda_initialized": False, "tolerances_predeclared": TOLERANCE,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "source_sha256": {**local_sources, str(Path(__file__).resolve()): sha(__file__), str(OWNER): sha(OWNER), str(NATIVE): sha(NATIVE)}}
    require(report["peak_rss_bytes"] <= 1024**3, "CPU preparation exceeded1GiB RSS")
    write(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--_rank", choices=("control", "candidate"))
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args._rank:
        rank_run(args._rank, args.output)
    elif args.cpu_check:
        cpu_check(args.output)
    elif args.run:
        controller(args.output)
    else:
        print(json.dumps({"status": "prepared_only", "gpu_calls": 0, "plan": str(PLAN)}, indent=2))
