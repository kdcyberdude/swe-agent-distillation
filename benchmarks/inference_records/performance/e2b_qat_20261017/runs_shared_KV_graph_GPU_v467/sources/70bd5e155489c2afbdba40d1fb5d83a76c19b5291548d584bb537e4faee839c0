"""Admit actual graph replay and unchanged native/candidate/native controls."""


def admit(result, profile, phases):
    graphs = result['attention_policy']['shared_graphs']
    assert graphs['prepared'] and not graphs['candidate_active']
    assert graphs['candidate_python_calls'] > 0 and graphs['alternate_graphs'] > 0
    assert 0 <= graphs['extra_Torch_reserved_bytes'] <= 512 * 2**20
    assert profile['restored'] and profile['native_graphs_restored']
    assert [p['name'] for p in phases] == ['native_prime', 'native_before', 'observed', 'native_after']
    assert all(len(p['responses']) == 24 for p in phases)
    for rows in zip(*(p['responses'] for p in phases[1:]), strict=True):
        for key in ('index', 'output_token_ids', 'finish_reason', 'cached_tokens',
                    'prompt_tokens', 'original_prompt_matches'):
            assert rows[0][key] == rows[1][key] == rows[2][key], key
    uniform = [r for r in profile['frames'] if not r['has_prefill'] and r['num_reqs'] == 24
        and r['scheduled_tokens'] == 120 and r['scheduled_per_request'] == [5] * 24]
    assert uniform
    assert all(r['q5_candidate_graph_replayed'] and r['target_full_graph'] for r in uniform)
    return dict(passed=True, uniform_candidate_graph_frames=len(uniform),
        graph_state=graphs, native_graphs_restored=True,
        controls_exact_including_cache_counts=True,
        scope='Actual candidate graph identity and exact seeded control arrays. '
              'Shared model/cache pool does not independently prove K/V byte identity; '
              'not a task-quality, MFU or sustained qualification.')
