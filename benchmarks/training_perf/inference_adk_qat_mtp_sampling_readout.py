"""Align native sampling rows by request, position and represented token prefix."""
import hashlib
import json


def point_key(point):
    return point['case_index'], point['absolute_position'], point['prefix_sha256']


def frame_points(record, tensors, requests, prompt, vocab_size):
    n = record['num_reqs']
    slots = tensors['input.idx_mapping'][:n]
    cu = tensors['input.cu_num_logits'][:n + 1]
    starts = tensors['input.query_start_loc'][:n + 1]
    positions, ids = tensors['input.positions'], tensors['input.input_ids']
    indices = tensors['input.logits_indices']
    expanded = tensors['input.expanded_idx_mapping']
    assert slots == record['idx_mapping_cpu'] and cu == record['cu_num_logits_cpu']
    assert len(slots) == n == len(record['req_ids']) and len(cu) == n + 1 and cu[0] == 0
    assert cu[-1] == len(indices) == len(expanded)
    points, states, emitted, draft_rows = [], [], [], []
    for i, internal in enumerate(record['req_ids']):
        response = requests[internal]
        slot, start, end = slots[i], starts[i], starts[i + 1]
        assert 0 <= start < end <= len(ids) == len(positions)
        assert positions[start:end] == list(range(positions[start], positions[start] + end - start))
        active = {name:tensors['sampling.' + name][slot]
                  for name in ('seeds', 'temperature', 'top_p', 'top_k', 'min_p')}
        cpu = {name:record['sampling_CPU'][name][slot] for name in active}
        expected = (active['seeds'] == 42 and abs(active['temperature'] - .2) <= 1e-7
            and abs(active['top_p'] - .95) <= 1e-7 and active['top_k'] == vocab_size and active['min_p'] == 0)
        states.append(dict(case_index=response['index'], slot=slot, GPU=active, CPU=cpu,
            CPU_GPU_equal=active == cpu, expected_sampling_params=expected,
            first_query_position=positions[start],
            request_GPU_computed_tokens=tensors['request.computed_tokens'][slot]))
        for row in range(cu[i], cu[i + 1]):
            token = indices[row]
            assert start <= token < end and expanded[row] == slot
            absolute = positions[token]
            assert all(ids[j] == prompt[positions[j]] for j in range(start, token + 1)
                       if positions[j] < len(prompt))
            prior = max(0, positions[start] - len(prompt))
            assert prior <= len(response['output_token_ids'])
            prefix = response['output_token_ids'][:prior] + [ids[j] for j in range(start, token + 1)
                                                           if positions[j] >= len(prompt)]
            assert len(prefix) == max(0, absolute + 1 - len(prompt))
            digest = hashlib.sha256(json.dumps(prefix, separators=(',', ':')).encode()).hexdigest()
            points.append(dict(case_index=response['index'], frame=record['index'], row=row,
                absolute_position=absolute, prediction_index=absolute + 1 - len(prompt),
                prefix_sha256=digest, represented_generated_prefix=prefix))
        count = tensors['num_sampled'][i]
        assert 0 <= count <= 5
        offset = positions[indices[cu[i]]] + 1 - len(prompt)
        sampled = tensors['sampled_token_ids'][i][:count]
        match = count == 0 or (offset >= 0 and sampled == response['output_token_ids'][offset:offset + count])
        emitted.append(dict(case_index=response['index'], offset=offset, sampled=sampled,
                            num_rejected=tensors['num_rejected'][i], client_prefix_matches=match))
        draft_rows += [(slot, step) for step in range(cu[i + 1] - cu[i] - 1)]
    return dict(points=points, active_states=states, emitted=emitted, valid_draft_rows=draft_rows,
        all_active_CPU_GPU_params_equal=all(s['CPU_GPU_equal'] for s in states),
        all_active_params_expected=all(s['expected_sampling_params'] for s in states),
        all_sampled_prefixes_match=all(s['client_prefix_matches'] for s in emitted))
