from benchmarks.training_perf import large_sft_fresh_GPU4_pending_KV_probe as candidate


def test_current_capture_and_both_arm_FP64_gates_preserve_original_numerics_and_balanced_cost_screen():
    source=candidate.source()
    for before,after in reversed(candidate.SEAMS):source=source.replace(after,before,1)
    assert source==candidate.inspect.getsource(candidate.parent.main)
    assert candidate.capture.load_diagnostic_metadata is candidate.metadata.load_capture
    assert candidate.capture.PREDECLARED_POLICY is candidate.metadata.oracle.PREDECLARED_POLICY
    assert candidate.main.__globals__['fp64'] is candidate.parent.fp64
    assert candidate.main.__globals__['candidate'] is candidate.parent.candidate
    assert candidate.main.__globals__['backward'] is candidate.parent.backward
    assert candidate.main.__globals__['execute'] is candidate.parent.execute
    assert "row['native_FP64']=fp64" in candidate.source() and "row['FP64']=fp64" in candidate.source()
