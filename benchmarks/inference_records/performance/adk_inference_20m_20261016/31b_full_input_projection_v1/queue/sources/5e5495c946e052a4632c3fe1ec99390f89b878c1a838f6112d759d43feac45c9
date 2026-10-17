"""Compare native QAT/TP2 row reductions on common real model activations."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from vllm.v1.worker.gpu_worker import Worker

from inference_bench import ROOT, MODELS, make_prompts, sha, write
from inference_mirage_screen import baseline_ready
from mirage_projection import errors

LAYERS = (15, 35, 55)


def references(x, packed, scales):
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    exact, rounded = [], []
    for start in range(0, packed.shape[0], 512):
        stop = min(start + 512, packed.shape[0])
        values = unpack_from_int32(packed[start:stop], 4, (stop - start, x.shape[1]))
        weights = values.double() * scales[start:stop].double().repeat_interleave(32, dim=1)
        exact.append(x.double() @ weights.t())
        rounded.append(x.double() @ weights.to(torch.bfloat16).double().t())
    return torch.cat(exact, dim=1), torch.cat(rounded, dim=1)


class QATProbeWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.capture_active = False
        self.captured = {}
        self.probe_layers = {}
        for name, layer in self.get_model().named_modules():
            for index in LAYERS:
                if name.endswith(f".layers.{index}.mlp.down_proj"):
                    self.probe_layers[index] = layer
                    def capture(module, inputs, output, index=index):
                        if self.capture_active and inputs[0].shape[0] == 1:
                            y = output[0] if isinstance(output, tuple) else output
                            self.captured[index] = {"x": inputs[0].detach().clone(),
                                                    "native": y.detach().clone()}
                    layer.register_forward_hook(capture)

    def begin_capture(self):
        if self.parallel_config.tensor_parallel_size != 1:
            raise ValueError("Capture full represented inputs from TP1")
        self.captured = {}
        self.capture_active = True

    def save_capture(self, directory):
        self.capture_active = False
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        for index, row in self.captured.items():
            torch.save({k: v.cpu() for k, v in row.items()}, output / f"layer{index}.pt")
        return {"rank": self.parallel_config.rank, "layers": list(self.captured)}

    def common_input(self, directory, output):
        from vllm.distributed import get_tp_group
        group = get_tp_group()
        rows = []
        for index, layer in self.probe_layers.items():
            if not layer.input_is_parallel or not layer.reduce_results:
                raise ValueError("Probe requires the native row-parallel reduction")
            x = torch.load(Path(directory) / f"layer{index}.pt", weights_only=True)["x"]
            if x.shape != (1, layer.input_size) or x.dtype != torch.bfloat16:
                raise ValueError("Preserve the full represented BF16 decode input")
            local = x.chunk(group.world_size, dim=1)[group.rank_in_group].contiguous().cuda()
            y = layer(local)
            y = y[0] if isinstance(y, tuple) else y
            torch.cuda.synchronize()
            path = Path(output) / f"layer{index}-rank{self.parallel_config.rank}.pt"
            torch.save({"output": y.cpu()}, path)
            rows.append({"layer": index, "rank": self.parallel_config.rank,
                         "input_shape": list(local.shape), "output": str(path)})
        return rows


def worker(args, spec):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, str(ROOT))
    args.output.mkdir(parents=True, exist_ok=False)
    tp = 1 if args.phase == "capture" else 2
    model = ROOT / "models" / MODELS[1]
    metadata = [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                for p in sorted(model.glob("*.safetensors"))]
    if sha(model / "config.json") != spec["model_config_sha256"] or metadata != spec["weights"]:
        raise ValueError("Preserve the measured stock checkpoint")
    quant = json.loads((model / "config.json").read_text())["quantization_config"]
    weights = quant["config_groups"]["group_0"]["weights"]
    if (quant["format"] != "pack-quantized" or weights["group_size"] != 32
            or weights["num_bits"] != 4 or weights["symmetric"] is not True):
        raise ValueError("Reference requires the original symmetric group32 int4 checkpoint")
    config = dict(model=str(model), dtype="bfloat16", kv_cache_dtype="auto",
        tensor_parallel_size=tp, pipeline_parallel_size=6 // tp,
        max_model_len=32768, max_num_seqs=6, max_num_batched_tokens=2048,
        gpu_memory_utilization=.8, enable_prefix_caching=False, seed=42,
        disable_log_stats=False, language_model_only=True, enforce_eager=True,
        compilation_config={"mode": 0},
        worker_cls="benchmarks.training_perf.inference_qat_probe.QATProbeWorker")
    if tp == 2:
        config["disable_custom_all_reduce"] = True
    write(args.output / "configuration.json", {"config": config,
        "versions": {k: importlib.metadata.version(k) for k in ("vllm", "torch", "compressed-tensors")},
        "source_sha256": sha(Path(__file__)), "model_config_sha256": sha(model / "config.json"),
        "weights": metadata,
        "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
        "scope": "Eager, untimed operator diagnostic. No serving precision/checkpoint changes."})
    llm = LLM(**config)
    if args.phase == "capture":
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        prompts = make_prompts(tokenizer, 1024, 1)
        write(args.output / "prompts.json", prompts)
        llm.collective_rpc("begin_capture")
        outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=2,
            min_tokens=2, ignore_eos=True), use_tqdm=False)
        write(args.output / "outputs.json", [{"token_ids": list(o.outputs[0].token_ids),
                                             "text": o.outputs[0].text} for o in outputs])
        llm.collective_rpc("save_capture", args=(str(args.output / "common"),))
    else:
        reports = llm.collective_rpc("common_input", args=(str(args.common), str(args.output)))
        write(args.output / "ranks.json", reports)
        # References use original signed int4 values and original BF16 scales.
        # This temporary dequantization is CPU validation only, never serving.
        result = []
        with safe_open(model / "model.safetensors", framework="pt", device="cpu") as file:
            for index in LAYERS:
                common = torch.load(args.common / f"layer{index}.pt", weights_only=True)
                prefix = f"model.language_model.layers.{index}.mlp.down_proj."
                packed, scales = (file.get_tensor(prefix + key) for key in ("weight_packed", "weight_scale"))
                ref, rounded = references(common["x"], packed, scales)
                candidates = [torch.load(p, weights_only=True)["output"] for p in sorted(args.output.glob(f"layer{index}-rank*.pt"))]
                if len(candidates) != 2 or not torch.equal(*candidates):
                    raise ValueError("Both TP2 peers must return the same reduced output")
                tensors = {**common, "candidate": candidates[0], "reference": ref,
                           "bf16_dequant_reference": rounded}
                torch.save(tensors, args.output / f"layer{index}-reference.pt")
                if (not all(torch.isfinite(t).all() for t in tensors.values())
                        or not common["x"].double().square().sum() or not ref.square().sum()):
                    write(args.output / "finite_failure.json", {"layer": index, "passed": False})
                    raise ValueError("Non-finite or zero QAT probe input/reference")
                row = {"layer": index, "input_shape": list(common["x"].shape),
                    "packed_weight_sha256": hashlib.sha256(packed.numpy().tobytes()).hexdigest(),
                    "weight_scale_sha256": hashlib.sha256(scales.view(torch.uint8).numpy().tobytes()).hexdigest(),
                    "native_error": errors(common["native"], ref),
                    "candidate_error": errors(candidates[0], ref),
                    "native_error_bf16_dequant_reference": errors(common["native"], rounded),
                    "candidate_error_bf16_dequant_reference": errors(candidates[0], rounded),
                    "bf16_output_mismatches": int((common["native"] != candidates[0]).sum())}
                result.append(row)
        write(args.output / "results.json", result)
        if any(r[key]["relative_l2"] > .01 or r[key]["max_error_over_reference_rms"] > .1
               for r in result for key in ("native_error", "candidate_error")):
            raise ValueError("TP2 QAT common-input numerical screen failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("suite", "worker"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("capture", "tp2"))
    parser.add_argument("--common", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if args.action == "worker":
        worker(args, spec)
        return
    baseline_ready(Path(spec["baseline_job"]), Path(spec["baseline_audit"]))
    if os.environ["CUDA_VISIBLE_DEVICES"].split(",") != spec["gpu_uuids"]:
        raise ValueError("Reserve physical0–5 through the queue")
    args.output.mkdir(parents=True, exist_ok=False)
    ipc = Path(tempfile.mkdtemp(prefix="qatnum-", dir="/alex/gemma_swe_artifacts"))
    write(args.output / "ipc.json", {"directory": str(ipc)})
    for phase in ("capture", "tp2"):
        temporary = ipc / phase
        temporary.mkdir()
        env = {**os.environ, "TMPDIR": str(temporary), "VLLM_RPC_BASE_PATH": str(temporary),
               "PYTHONDONTWRITEBYTECODE": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
               "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MAX_JOBS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
               "FLASHINFER_WORKSPACE_BASE": str(args.output / "cache/flashinfer")}
        for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            env[key] = str(args.output / "cache" / phase / key)
        command = [sys.executable, str(Path(__file__).resolve()), "worker", "--spec", str(args.spec),
                   "--phase", phase, "--common", str(args.output / "capture/common"),
                   "--output", str(args.output / phase)]
        with (args.output / f"{phase}.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=400, check=True)
        if phase == "capture" and any(not (args.output / "capture/common" / f"layer{i}.pt").exists() for i in LAYERS):
            raise ValueError("Capture all three real native decode inputs before TP2 execution")
    write(args.output / "completion.json", {"completed": True, "promoted": False,
        "scope": "Three actual MLP inputs, native and TP2/NCCL row reductions versus FP64. "
                 "Operation evidence, not full-model first-divergence isolation or general quality proof."})


if __name__ == "__main__":
    main()
