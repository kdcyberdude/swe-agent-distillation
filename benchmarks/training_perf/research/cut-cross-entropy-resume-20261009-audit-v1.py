"""Source/metadata-only applicability decision; never imports a framework."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent
PREFIX = "cut-cross-entropy-resume-20261009-"
started = time.monotonic()
assert os.sched_getaffinity(0) == {46} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert resource.getrlimit(resource.RLIMIT_AS)[0] <= 128 * 2**20


def write(name, data):
    path = OUT / (PREFIX + name)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    return path


def source(relative):
    path = ROOT / relative
    data = path.read_bytes()
    assert len(data) <= 2**20
    return data.decode(), {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


local = {}
paths = ["benchmarks/resum_training.py", "benchmarks/training_perf/sft.py",
    "benchmarks/training_perf/research/sft_quality_nll_v1.py",
    "grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py",
    "grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v18.py",
    "grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v22.py",
    "grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v25.py",
    "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py",
    "grpo_workstation_lab/adapters/qat_actor_eager_native_norm_forward_v2.py",
    "benchmarks/training_perf/research/sft31-native-packed-backward-resume-20261008-cache-v1.py",
    "benchmarks/training_perf/research/sft31-quality-native-final-cache-cost-v1.json",
    "benchmarks/training_perf/research/sft31-layer-backward-owner-v1-cpu-checks.json",
    "benchmarks/training_perf/research/sft31-layer-backward-owner-v1-admission.json"]
texts = {}
for relative in paths:
    texts[relative], local[relative] = source(relative)
r = texts[paths[0]]
assert "logits = head(states).float()" in r and "positions - 1" in r
assert "torch.tanh(logits / softcap) * softcap" in r and "torch.log_softmax" in r
assert "results.append(checkpoint(one_chunk" in r
factory = texts[paths[3]]
assert "policy.to(dtype=torch.bfloat16)" in factory and "ignored_params={tied}" in factory
assert "fully_shard(layer, mesh=mesh)" in factory and 'value.to(device="cuda")' in factory
native = texts[paths[7]]
node = next(n for n in ast.parse(native).body if isinstance(n, ast.ClassDef) and n.name == "NativeMarlinFixedBase")
forward = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
assert "return _native_forward(inputs, spec)" in ast.get_source_segment(native, forward)
assert "ctx.save_for_backward(dense_weight)" in ast.get_source_segment(native, forward)
assert "_GPU_CACHE[device] = cache =" in native and "cache['layer'] != layer" in native
assert "clear_native_marlin_gpu_cache()" in texts[paths[8]]

remote = {"repo": "unslothai/cut-cross-entropy", "scope": "Pinned source inspection only; no install or execution", "files": {}}
try:
    def fetch(url):
        with urlopen(Request(url, headers={"User-Agent": "gemma-swe-source-audit"}), timeout=8) as response:
            data = response.read(2**20 + 1)
        assert len(data) <= 2**20
        return data
    commit_url = "https://api.github.com/repos/unslothai/cut-cross-entropy/commits/main"
    commit_data = fetch(commit_url)
    commit = json.loads(commit_data)
    remote.update(commit_sha=commit["sha"], commit_url=commit["html_url"], tree_sha=commit["commit"]["tree"]["sha"],
                  API_response_sha256=hashlib.sha256(commit_data).hexdigest())
    with (OUT / (PREFIX + "upstream-commit-response-v1.json")).open("xb") as stream:
        stream.write(commit_data)
    for filename in ("linear_cross_entropy.py", "cce.py", "cce_lse_forward.py", "indexed_dot.py", "cce_backward.py", "utils.py"):
        url = "https://raw.githubusercontent.com/unslothai/cut-cross-entropy/" + commit["sha"] + "/cut_cross_entropy/" + filename
        data = fetch(url)
        ast.parse(data)
        path = OUT / (PREFIX + "upstream-" + filename.removesuffix(".py") + "-v1.txt")
        with path.open("xb") as stream:
            stream.write(data)
        remote["files"][filename] = {"url": url, "path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    remote["status"] = "PINNED_PRIMARY_SOURCE"
except Exception as exc:
    remote.update(status="PRIMARY_SOURCE_PIN_INCOMPLETE", error={"type": type(exc).__name__, "message": str(exc)})
write("primary-source-binding-v1.json", remote)

checks = json.loads(texts[paths[11]])
dense_padded = sum(checks["logical_padded_BF16_bytes_per_layer"].values())
prepared = 16535715840  # Earned FULL240 mapped manifest total, not read from its tensor payloads.
head = 262144 * 5376 * 2
result = {
    "status": "HELD_APPLICABILITY_AUDIT_NO_INTEGRATION",
    "paper": {"url": "https://arxiv.org/html/2411.09009v2", "revision": "v2", "title": "Cut Your Losses in Large-Vocabulary Language Models"},
    "fork": remote,
    "official_upstream": "https://github.com/apple-aiml-research/ml-cross-entropy",
    "source_pins": local,
    "current_contract": {
        "heads": "Both frozen tied heads and hidden operands are BF16. 31B head H5376; E2B H1536; vocabulary262144; softcap30.",
        "loss": "Select original target positions first, hidden[pos-1], then BF16 dense head output -> float32 -> tanh softcap -> float32 log_softmax. Split only target rows into128-row chunks. Native checkpoint repeats each head chunk for training VJP.",
        "SFT_reduction": "-sum(logprobs)*world/global_target_tokens, same shifted masks and q/v LoRA32 alpha64. Head/classifier frozen, require input VJP only.",
        "CCE_seam": "Inside selected_logprobs.one_chunk only: -linear_cross_entropy(states, head.weight, labels.squeeze(-1), softcap=30, shift=False, reduction='none', filter_eps=None). Preserve outer masks/chunks/global weighting. Explicit new implementation, not an HF Gemma4 patch or GRPO observer replacement.",
        "heldout": "Original common-native scorer remains44 real rows/23 repositories/2850 target tokens/74311 input tokens,48 physical rows and8 forwards/rank including padding. Native eval context, state/RNG/mode restoration and original bootstrap10K seed7 margin0.01 stay required."
    },
    "arithmetic_risks": [
        "Fork forward uses FP32 dot accumulators directly before softcap, removing original BF16 logit rounding; separately accumulated indexed target dot can differ from original GEMM target element.",
        "Vocabulary-tile logsumexp has a different reduction association. Mathematical loss equivalence does not establish native scored-row equality.",
        "Fork backward supports BF16 embeddings, rounds probability-gradient tiles to embedding dtype before dE GEMM and accumulates dE in embedding dtype. Disable default 'high' gradient filtering for first screen; classifier frozen means no dC.",
        "Apple current 'cce_exact' and accumulator/filter API differ from this fork; neither name supplies exact current native arithmetic. No direct documented Gemma4 HF patch.",
        "GRPO requires arbitrary incoming logprob weights/clipping and original q semantics; SFT/component success would not qualify a GRPO replacement."
    ],
    "materiality": {
        "axis": "Avoid global vocabulary-logit/logsoftmax memory traffic and training head checkpoint recomputation; may reduce memory and head latency. No measured whole-step saving yet.",
        "native_chunk_bytes": {"BF16_logits": 128*262144*2, "one_FP32_vocab_tensor": 128*262144*4},
        "upper_limit": "CCE cannot remove hidden-state/body/FSDP/prepared-weight costs or the necessary head dot product. Paper all-token memory/speed claims are not applicable to already-selected128-row local chunks.",
        "existing_profile_gap": "125s scoring totals are whole scorer measurements; current complete-update profile does not profile heldout scoring. No local head/scorer time decomposition is earned by this audit.",
        "prior_CCE_search": "No cut_cross_entropy/linear_cross_entropy/cce_exact trial found in inspected benchmark/adapters sources and named trial metadata. This is a scoped negative search, not proof no unindexed trial exists. Existing FP32 head numerical failures are a distinct candidate and remain failures.",
        "next_decision": "First obtain head-only fraction versus original preparation/FSDP/copy spans in a bounded retained-state native scorer diagnostic; screen CCE only if exposed head cost is material. No blind full-six integration."
    },
    "held_component_screen": {
        "prerequisites": "Pinned complete package/dependency/source closure and root-approved isolated environment; this audit installs nothing. Earn represented same-BF16 H/W, targets and incoming per-row gradient fixtures; no retained31B SFT head fixture was identified. Reusing GRPO hidden states is operation-only, not SFT/source qualification.",
        "numerics": "Same BF16 H/W, full vocabulary, original softcap/masks/shift, real current target labels and incoming row weights. Native and filter-disabled CCE against streamed FP64 dot/softcap/LSE/full dH reference; never materialize FP64 full classifier. Retain native BF16-rounding-boundary reference separately. All finite, per-row loss/gradient error distributions, p99/max/significant outliers and cancellation rows.",
        "prospective_gate": "Declare before assessment: candidate FP64 loss/row-gradient RMS errors <=1.5x corresponding native RMS +1e-6 reference RMS; gradient row relativeL2 <=0.01; significant-coordinate outliers beyond1.5 BF16 ULP plus1e-4 row-reference RMS require explicit causal review, never silently relax. Native failure is retained and blocks automatic admission. Scorer reuse additionally requires per-example/global NLL drift <=1e-4 and bootstrap-upper-bound drift <=1e-4 (1% of original0.01 margin); otherwise retain original common-native scorer.",
        "budget": {"GPU": "one exclusively owned SM120; later SM89 only if first numerics/timing merit", "CPU": 1, "math_threads": 1, "RAM_GiB": 8, "VRAM_GiB": 8, "disk_GiB": 4, "worker_seconds": 240, "outer_seconds": 270},
        "cost_scope": "Only after represented fixture exists. Full-vocabulary tiled FP64 reference is the expensive prerequisite; first screen tiny16 selected rows, then native/CCE32/128-row ABBA head-only FW+VJP. No model/optimizer/episode. Stop nonfinite/incorrect/lower-speed/no-material-head-share candidates before integration.",
        "qualification_scope": "Forward-only scorer qualification separate from training dH qualification; head component success cannot promote best training or prove equivalent heldout quality."
    },
    "eval_cache_alternative": {
        "source_cause": "Original native._current_layer evicts on layer changes; normv2 clears before multipiece cats even in no_grad forward. Eight physical forwards/rank repeat all60 immutable preparation paths. Selected training hot7 lifetime assumes ascending+descending traversals and cannot be reused for eval unchanged.",
        "storage_estimate": {"all60_prepared_INT4_scales_bytes": prepared, "prepared_GiB": prepared/2**30, "BF16_tied_embedding_head_GiB": head/2**30, "old410_padded_dense_shard_estimate_GiB": dense_padded/6/2**30, "combined_GiB_before_other_buffers": (prepared+head+dense_padded/6)/2**30},
        "fit_decision": "All60 cache cannot fit23GiB4090 caps with present GPU-resident dense frozen shards (~27.12GiB combined before attention/workspaces). Estimate uses earned old padded410 topology; it is not measured GPU RSS. Partial eval-only retention may fit; actual current eval peaks/prepared bytes/clear calls must be measured first.",
        "held_profile": "Native arithmetic unchanged; parent-source-bind wrapper annotates selected_logprobs/head, native preparation/repack/upload, FSDP unshard waits and norm clears during one complete original44-row scorer. Resource/cost must be prespecified after actual selected setup/snapshot route identified; no full-model scorer replay solely to reproduce scores.",
        "quality": "Cache selected within native eval context and removed in finally; no optimizer/RNG/state changes. Native scorer44 rows/masks/reduction and .01 bootstrap criterion unchanged. Storage-only byte/lifetime validation precedes performance comparison."
    },
    "unused_dense_forward_followup": {
        "source_fact": "NativeMarlinFixedBase forward validates dense_weight and saves it for input VJP but uses only packed _native_forward for output; FSDP loader still shards and loads those frozen dense weights. No_grad eval needs no dense VJP.",
        "prior_evidence": "Backward-only gather gate and two-layer checkpoint-owner CUDA trials exist (README lines61-69): gate exact FW/VJP and fewer NCCL gathers; two-layer hook/DTensor/replay pass but gradient strict failures retained and localized to attention backward. Full60 route remains unqualified; old CPU draft is not a fresh ready integration.",
        "future_exact_GPU_dequant": "Packed INT4+represented BF16 scales -> exact original decompress then BF16 rounding/orientation before unchanged dense native input VJP. Byte qualification against represented original dense effective weight required before claiming arithmetic unchanged. Not implemented/tested by this audit.",
        "decision": "Use complete-update profile to distinguish unnecessary logical BF16 FSDP gathers from head traffic. Logical bytes/counts are not PCIe wire traffic. Removing dense forward/eval shards could enable larger prepared residency, but requires prospective loader/FSDP/saved-tensor ownership qualification."
    },
    "resource_receipt": {"cpu": 46, "math_threads": 1, "CUDA_VISIBLE_DEVICES": "", "AS_limit_bytes": resource.getrlimit(resource.RLIMIT_AS)[0], "VmHWM_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, "wall_seconds": time.monotonic()-started, "scope": "Small stdlib source/metadata reads and bounded GitHub primary-source HTTP only; no tensor/model/trace payload, framework import, install, GPU/queue/service action"}
}
path = write("applicability-decision-v1.json", result)
print(json.dumps({"output": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "primary_source_status": remote["status"], "resource": result["resource_receipt"]}))
