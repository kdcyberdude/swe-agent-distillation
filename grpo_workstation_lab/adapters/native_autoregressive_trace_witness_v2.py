"""Skip only observed partial-prefill rows before V1 action-score witness."""
from pathlib import Path

import native_autoregressive_trace_witness_v1 as prior
import native_autoregressive_trace_bridge_v1 as bridge
import native_current_density_probe_v1 as source

_observe_action = prior.observe_native_call


def observe_native_call(original, sampler, logits, batch):
    active = getattr(sampler, "_grpo_trace_requests", {})
    if any(native in active for native in batch.req_ids):
        source.require(len(batch.req_ids) == 1 and batch.num_draft_tokens == 0,
            "One non-speculative exact trace request required")
        prediction_positions = batch.positions[batch.logits_indices].tolist()
        source.require(len(prediction_positions) == 1, "One actual prediction position required")
        prompt_len = active[batch.req_ids[0]]["prompt_token_count"]
        if prediction_positions[0] < prompt_len - 1:
            return original(sampler, logits, batch)  # Explicit partial-prefill, no committed action.
        slot = int(batch.idx_mapping_np[0])
        action_position = int(sampler.req_states.total_len.gpu[slot].item()) - int(sampler.req_states.prompt_len.gpu[slot].item())
        source.require(prediction_positions[0] == prompt_len + action_position - 1,
            "Actual prediction position and current autoregressive action differ")
    return _observe_action(original, sampler, logits, batch)


def install():
    manifest, _case = bridge.admission()
    relative = str(Path(__file__).resolve().relative_to(source.ROOT))
    source.require(manifest["source_sha256"].get(relative) == source.sha(__file__), "Partial-prefill successor source changed")
    prior.observe_native_call = observe_native_call
    prior.install()
