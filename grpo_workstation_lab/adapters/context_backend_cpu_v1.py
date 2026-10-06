"""Record source-backed attention limits using config and meta tensors only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
OUT = LAB / "experiments/CONTEXTBACKENDCPU1.json"
COMMIT = "cf30153c4c131c8164ee7798e5022d810682e2cb"
PREFIX = f"https://raw.githubusercontent.com/pytorch/pytorch/{COMMIT}/"
SOURCES = {
    "math": "aten/src/ATen/native/transformers/attention.cpp",
    "filters": "aten/src/ATen/native/transformers/cuda/sdp_utils.cpp",
    "launch": "aten/src/ATen/native/transformers/cuda/attention.cu",
    "forward_kernels": "aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernels/cutlassF.h",
    "backward_kernels": "aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernels/cutlassB.h",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect() -> dict:
    import torch
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError("This inspection requires hidden CUDA and no initialized device")
    if torch.version.git_version != COMMIT:
        raise RuntimeError("Installed Torch revision changed")
    base = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
    config = Gemma4TextConfig.from_pretrained(base, local_files_only=True)
    layers = []
    for i, kind in enumerate(config.layer_types):
        c = config.per_layer_config[i]
        layers.append({"index": i, "type": kind, "head_dim": c.head_dim,
                       "query_heads": c.num_attention_heads,
                       "kv_heads": c.num_key_value_heads})
    rows = []
    for length in (8192, 16384, 32768, 65536):
        q = torch.empty((1, config.num_attention_heads, length, 512), device="meta")
        k = torch.empty_like(q)
        scores = q @ k.transpose(-1, -2)
        rows.append({"sequence_tokens": length, "score_shape": list(scores.shape),
                     "fp32_one_score_matrix_gib": scores.numel() * 4 / 2**30,
                     "bf16_one_score_matrix_gib": scores.numel() * 2 / 2**30,
                     "storage": "meta_only; no values or CUDA allocation"})
    source_records = {}
    for name, path in SOURCES.items():
        with urlopen(PREFIX + path, timeout=30) as response:
            data = response.read()
        source_records[name] = {"url": PREFIX + path,
                                "sha256": hashlib.sha256(data).hexdigest(),
                                "bytes": len(data)}
        # Pin the mechanisms used in the conclusion rather than inferring from names.
        text = data.decode()
        required = {
            "math": ("allowFP16BF16ReductionMathSDP", "at::matmul(query, key_expanded.transpose"),
            "filters": ("const auto max_size = c10::SymInt(256)",
                        "check_sm_version<sm50, sm121>",
                        "false /*supports_grouped_query_attention=*/"),
            "launch": ("value.size(3) > Kernel::kMaxK", "dispatch_cutlassF<scalar_t>"),
            "forward_kernels": ("bfloat16_t> && 80 <= cc && cc <= 121",
                                "true, 32, 128, 65536, true, true"),
            "backward_kernels": ("cutlass::bfloat16_t, true, false, false, 128, 64, 65536",),
        }[name]
        if not all(anchor in text for anchor in required):
            raise RuntimeError(f"Expected source mechanism missing: {name}")
    local = [Path(__file__), base / "config.json",
             LAB / "adapters/replay_v3_first.py", LAB / "adapters/qat_train.py",
             ROOT / "benchmarks/resum_training.py",
             Path(__import__("transformers.integrations.sdpa_attention", fromlist=["__file__"]).__file__)]
    return {
        "schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "cpu_source_and_symbolic_shape_observation; no GPU qualification",
        "torch": {"version": torch.__version__, "git_version": COMMIT,
                  "cuda_build": torch.version.cuda,
                  "math_fp16_bf16_reduction_allowed": torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
                  "gemm_bf16_reduction_allowed": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                  "cuda_initialized": torch.cuda.is_initialized()},
        "model": {"path": str(base), "hidden_size": config.hidden_size,
                  "layer_counts": dict(Counter(config.layer_types)),
                  "sliding_window_tokens": config.sliding_window, "layers": layers},
        "symbolic_score_matrices": rows, "official_source": source_records,
        "local_source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in local},
        "source_inference": {
            "existing_replay": "replay_v3_first.score forces uncompiled MATH; qat_train shards parameters, not sequence or attention heads. Each rank receives the full sequence.",
            "unchunked_math": "At 32768 tokens one FP32 [1,32,L,L] score matrix is 128 GiB; at 65536 it is 512 GiB. Even BF16 equivalents 64/256 GiB exceed any selected card. This implementation cannot qualify those lengths without changing attention computation/distribution.",
            "checkpoint_offload": "Checkpointing and saved-tensor CPU offload alone do not remove the transient output of this dense matmul.",
            "flash": "Installed-revision CUDA Flash SDPA filters reject head dimension 512. cuDNN SDPA's shape limits also reject 512.",
            "efficient": "Memory efficient SDPA's source permits sm89/sm120 and aligned dimension 512; generated BF16 forward/backward kernels include max-K 65536. This is a viable source candidate, not proof the installed binary launches or passes numerical/backward gates.",
            "gqa": "Efficient SDPA does not accept unequal query/KV head counts. The installed Transformers SDPA wrapper repeats KV for head dimension 512 or explicit masks; the <=256/no-mask branch enables GQA and needs a forced-efficient wrapper to repeat KV explicitly.",
        },
        "qualification_remaining": ["exact installed efficient kernel launch on both GPU types",
                                    "causal and 1024-token sliding masks including arbitrary prefixes",
                                    "finite q/v LoRA backward and original-context policy score parity",
                                    "full model memory/65,536-token training and serving qualification"],
        "not_established": ["universal hardware impossibility", "observed long-context GPU OOM",
                            "efficient backend numerical parity", "real GRPO update"],
        "command": "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/context_backend_cpu_v1.py --write",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        result = collect()
        with OUT.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    else:
        result = json.loads(OUT.read_text())
        if any(digest(ROOT / path) != value for path, value in result["local_source_sha256"].items()):
            raise RuntimeError("Local source changed after the CPU observation")
    print(json.dumps({"artifact": str(OUT), "sha256": digest(OUT),
                      "matrices": result["symbolic_score_matrices"],
                      "cuda_initialized": result["torch"]["cuda_initialized"]}))


if __name__ == "__main__":
    main()
