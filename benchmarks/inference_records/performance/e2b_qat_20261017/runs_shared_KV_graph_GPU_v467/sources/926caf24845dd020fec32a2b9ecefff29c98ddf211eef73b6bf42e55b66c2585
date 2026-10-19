"""Keep native and split2 q5 graph variants on one initialized model/cache pool."""


def prepare(manager, capture, policy):
    if manager._max_full_descs_to_capture is not None or manager._capture_mem_samples is not None:
        return False  # The throwaway memory-profiling manager must stay unchanged.
    native = {d:g for d,g in manager.graphs.items() if d.cg_mode.name == 'FULL'
        and d.num_tokens == 120 and d.num_reqs == 24 and d.num_active_loras == 0
        and d.num_ubatches == 1 and (d.max_query_len == 5 or d.uniform_token_count == 5)}
    if not native:
        return False
    old_descs = manager._capture_descs
    mode = next(iter(native)).cg_mode
    try:
        for desc in native:
            del manager.graphs[desc]
        manager._capture_descs = {mode:list(native)}
        policy.enabled = True
        capture()
        candidate = {d:manager.graphs[d] for d in native}
    finally:
        manager.graphs.update(native)
        manager._capture_descs = old_descs
        policy.enabled = False
    manager.native_q5_graphs = native
    manager.split2_q5_graphs = candidate
    return True


def select(manager, policy, enabled):
    graphs = manager.split2_q5_graphs if enabled else manager.native_q5_graphs
    manager.graphs.update(graphs)
    policy.enabled = enabled
