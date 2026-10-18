import inspect

from benchmarks.training_perf import large_sft_marlin_fused_vjp_reuse_probe as worker


def test_only_candidate_import_changes_existing_actual_input_oracle_and_cost_screen():
    changed=worker.source()
    assert changed.count('large_sft_marlin_fused_vjp_reuse as fused')==2
    assert changed.replace('large_sft_marlin_fused_vjp_reuse as fused','large_sft_marlin_fused_vjp as fused')==inspect.getsource(worker.parent.main)
    assert worker.main.__globals__['validate_plan'] is worker.parent.validate_plan
    assert worker.main.__globals__['accurate'] is worker.parent.accurate
    assert worker.POLICY is worker.parent.POLICY
