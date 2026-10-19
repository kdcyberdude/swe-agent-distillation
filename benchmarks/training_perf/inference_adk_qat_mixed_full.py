"""Capture native general FULL fallbacks while preserving uniform decode priority."""
from dataclasses import replace


def promote_mixed_graphs(manager, full, piecewise):
    if hasattr(manager, '_mixed_full_policy'):
        raise ValueError('Mixed graph plan is already installed')
    original_full = list(manager._capture_descs.get(full, []))
    mixed = manager._capture_descs[piecewise]
    if not mixed or any(d.num_reqs is not None or d.uniform_token_count is not None
                        or d.max_query_len is not None for d in mixed):
        raise ValueError('Require the original unpadded general piecewise descriptors')
    replacements = {}
    singles = multiples = 0
    for descriptor in mixed:
        requests = min(descriptor.num_tokens, manager.max_num_reqs)
        choices = []
        if descriptor.num_tokens <= manager.max_num_reqs:
            choices.append(replace(descriptor, cg_mode=full, num_reqs=requests, max_query_len=1))
            singles += 1
        if descriptor.num_tokens > 1:
            choices.append(replace(descriptor, cg_mode=full, num_reqs=requests,
                                   max_query_len=descriptor.num_tokens))
            multiples += 1
        replacements[descriptor] = choices
    candidates = {key: [choice for d in values for choice in replacements.get(d, [d])]
                  for key, values in manager._candidates.items()}
    for key, previous in manager._candidates.items():
        uniforms = [d for d in previous if d.cg_mode == full]
        if any(before is not after for before, after in zip(uniforms, candidates[key], strict=False)):
            raise ValueError('Original uniform FULL graphs must retain their exact objects and priority')
        if any(d.cg_mode == piecewise for d in candidates[key]):
            raise ValueError('Unconverted piecewise candidate')
    captured = original_full+[d for values in replacements.values() for d in values]
    if len(set(captured)) != len(captured):
        raise ValueError('Duplicate full-graph descriptor')
    manager._capture_descs[full] = sorted(captured, key=lambda d: d.num_tokens, reverse=True)
    manager._candidates = candidates
    manager._mixed_full_policy = dict(enabled=True, uniform_graphs_preserved=True,
        original_piecewise_captures_preserved=True, original_piecewise_graphs=len(mixed),
        query_length_paths_preserved=True, original_uniform_graphs=len(original_full),
        added_mixed_graphs=singles+multiples, single_query_mixed_graphs=singles,
        multi_query_mixed_graphs=multiples,
        capture_token_counts=sorted({d.num_tokens for d in captured}))
