"""Narrow ms-swift GRPO hooks for a single K=6, one-microbatch CPU gate.

Use as ``class LabTrainer(MSContractMixin, swift...GRPOTrainer)``. This is a
diagnostic objective shim, not a multi-rank training implementation.
"""

from collections import defaultdict


def population_advantages(samples, rewards_per_func, reward_weights):
    """Return one population-standardized reward per source row, keyed by request_id."""
    import torch

    if len(samples) != rewards_per_func.shape[0]:
        raise ValueError("sample/reward row count mismatch")
    rewards = (rewards_per_func * reward_weights.unsqueeze(0)).nansum(dim=1)
    by_request = {}
    prompt_by_request = {}
    for sample, reward in zip(samples, rewards):
        rid = sample.request_id
        if not rid or not sample.prompt_id:
            raise ValueError("prompt_id and request_id are required")
        if rid in by_request and not torch.allclose(reward, by_request[rid], atol=1e-6):
            raise ValueError(f"inconsistent reward for request_id={rid}")
        if rid in prompt_by_request and sample.prompt_id != prompt_by_request[rid]:
            raise ValueError(f"inconsistent prompt for request_id={rid}")
        by_request[rid] = reward
        prompt_by_request[rid] = sample.prompt_id
    groups = defaultdict(list)
    for rid, prompt in prompt_by_request.items():
        groups[prompt].append(rid)
    advantage_by_request = {}
    for request_ids in groups.values():
        if len(request_ids) != 6:
            raise ValueError("each prompt must have exactly six distinct attempts")
        group = torch.stack([by_request[rid] for rid in request_ids])
        mean = group.mean()
        std = group.std(correction=0)
        for rid, reward in zip(request_ids, group):
            advantage_by_request[rid] = torch.where(std > 0, (reward - mean) / std.clamp_min(1e-12), 0.)
    return torch.stack([advantage_by_request[s.request_id] for s in samples])


class MSContractMixin:
    """Override pinned GRPOTrainer's advantage and postprocessing hooks.

    Requires one process, one generation/gradient-accumulation microbatch, one
    six-attempt prompt, and beta=0. The upstream per-row mean loss then becomes
    an equal per-episode token mean after the advantage rescaling below.
    """

    def _compute_advantages(self, samples, rewards_per_func, batch_encoded_inputs):
        if self.num_generations != 6 or self.beta != 0 or self.advantage_estimator != "grpo":
            raise ValueError("MS0 requires K=6 GRPO and beta=0")
        return population_advantages(samples, rewards_per_func, self.reward_weights)

    def _postprocess_batch(self, samples, batch_encoded_inputs):
        if (len(batch_encoded_inputs) != 1 or self.accelerator.num_processes != 1
                or self.args.gradient_accumulation_steps != 1 or self.num_iterations != 1
                or self.loss_type != "grpo" or not self.dynamic_num_samples
                or len({s.prompt_id for s in samples}) != 1):
            raise ValueError("MS0 requires one process and one dynamic GRPO microbatch")
        super()._postprocess_batch(samples, batch_encoded_inputs)
        batch = batch_encoded_inputs[0]["grpo_batch"]
        if len(samples) != batch.completion_mask.shape[0]:
            raise ValueError("collation changed the source-row order or count")
        counts = batch.completion_mask.sum(dim=1)
        totals = defaultdict(int)
        for sample, count in zip(samples, counts.tolist()):
            if count <= 0:
                raise ValueError("every segment needs an action token")
            totals[sample.request_id] += count
        row_count = len(samples)
        for i, (sample, count) in enumerate(zip(samples, counts.tolist())):
            # Upstream grpo reduction: mean(row token loss) then mean(rows).
            # This factor converts each row to its original episode's 1/6 share.
            factor = row_count * count / (6 * totals[sample.request_id])
            batch.advantages[i] *= factor
