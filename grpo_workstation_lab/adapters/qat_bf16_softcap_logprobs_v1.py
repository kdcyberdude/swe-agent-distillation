"""Keep the Gemma final softcap in the head output dtype, as vLLM does."""

from typing import Any


def selected_logprobs(hidden: Any, head: Any, input_ids: Any, action_positions: Any,
                      *, chunk_size: int, softcap: float | None) -> Any:
    import torch
    from torch.utils.checkpoint import checkpoint

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    results = []
    for positions in action_positions.split(chunk_size):
        preceding = hidden.index_select(0, positions - 1)
        targets = input_ids.index_select(0, positions).unsqueeze(-1)

        def one_chunk(states: Any, labels: Any) -> Any:
            logits = head(states)
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            return torch.log_softmax(logits.float(), dim=-1).gather(-1, labels).squeeze(-1)

        results.append(checkpoint(one_chunk, preceding, targets, use_reentrant=False))
    return torch.cat(results)
