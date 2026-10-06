"""All-PP trace scope from actual V5 request receipts, without sampler claims."""
import hashlib
import json
from pathlib import Path

import native_autoregressive_trace_bridge_v1 as bridge
import native_current_density_probe_v1 as source


def provenance(receipt, prompt, case):
    prompt_sha = hashlib.sha256(json.dumps(case["prompt"], separators=(",", ":")).encode()).hexdigest()
    source.require(receipt["native_request_id"].startswith("cmpl-" + bridge.REQUEST_ID + "-0-")
        and receipt["prompt_sha256"] == prompt_sha and receipt["prompt_token_count"] == len(case["prompt"])
        and receipt["policy_version"] == "base" and receipt["lora_request"] is None
        and receipt["loaded_lora_adapter_ids"] == [] and prompt == case["prompt"],
        "Actual V5 original prompt/native request trace scope differs")
    return {"prompt_sha256": prompt_sha, "prompt_token_count": len(case["prompt"]),
        "trace_token_ids": list(case["generated"]), "native_request_id": receipt["native_request_id"],
        "pid": receipt["pid"], "pp_rank": receipt["pp_rank"], "invocation_id": receipt["invocation_id"],
        "trace_origin": "root_declared_exact_T; actual forcing and raw current density witnessed separately on PP2",
        "actual_V5_native_request_receipt_observed": True, "this_is_per_rank_sampling_evidence": False}


def install():
    manifest, case = bridge.admission()
    relative = str(Path(__file__).resolve().relative_to(source.ROOT))
    source.require(manifest["source_sha256"].get(relative) == source.sha(__file__), "All-PP trace provenance source changed")
    import vllm30_v2_resident_hook_v5 as hook
    original = hook.before_request
    source.require(not getattr(original, "_grpo_all_PP_trace_provenance", False), "Duplicate all-PP trace provenance install")
    def observed(runner, request, native_request_id):
        receipt = original(runner, request, native_request_id)
        if receipt.get("event") == "internal_sampler_warmup":
            return receipt
        value = provenance(receipt, request.prompt_token_ids, case)
        source.require(not getattr(runner, "_grpo_trace_provenance", {}), "Only one root-declared trace request admitted per PP")
        runner._grpo_trace_provenance = {native_request_id: value}
        return receipt
    observed._grpo_all_PP_trace_provenance = True
    hook.before_request = observed
