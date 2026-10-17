import inspect

from benchmarks.training_perf import large_sft_bf16_linear_probe as probe


def test_tiling_probe_keeps_entire_actual_input_and_fixed_fp64_gate_source():
    original = inspect.getsource(probe.parent.run)
    changed = probe.render_run(original)
    assert changed.replace("tile=plan['tile']",'tile=(64,128,32)') == original
    assert 'reference = incoming.double()@weight.double()' in changed
    assert "for m in checks.values()" in changed
    assert "m['max_representation_excess_over_RMS'] <= .02" in changed
    assert "('original_returned_gradient_FP64',original)" in changed


def test_shape_screen_repeats_both_native_and_candidate_inputs_before_same_fp64_reference():
    from benchmarks.training_perf import large_sft_bf16_shape_probe as shape
    original = inspect.getsource(probe.parent.run)
    changed = shape.render_run(original)
    inverse = changed.replace(shape.AFTER,shape.BEFORE,1).replace("tile=plan['tile']",'tile=(64,128,32)')
    assert inverse == original
    assert changed.index('incoming = incoming.repeat') < changed.index('reference = incoming.double()@weight.double()')
    assert changed.index('original = original.repeat') < changed.index('reference = incoming.double()@weight.double()')
