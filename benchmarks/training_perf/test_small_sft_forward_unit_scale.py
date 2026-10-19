"""Protect the exact unit gate, native equations, and original cost bracket."""
import inspect

import small_sft_forward_unit_scale as candidate
import small_sft_forward_unit_scale_probe as probe


def test_native_work_and_rounded_scale_identity():
    original=candidate.native().SOURCE
    changed=candidate.source()
    assert changed.count('tl.dot(')==original.count('tl.dot(')==2
    assert 'if tl.sum((alpha!=1.).to(tl.int32),0)>0:' in changed
    assert 'numerator=tl.dot(probability.to(tl.bfloat16),value,numerator)' in changed
    assert 'denominator=denominator*alpha+tl.sum(probability,1)' in changed
    assert 'out_dtype=tl.float16' not in changed
    assert 'tl.float16' not in changed


def test_cost_bracket_and_native_layout_are_retained():
    original=inspect.getsource(probe.parent.main)
    changed=probe.rewrite(original)
    compile(changed,'unit-scale-probe','exec')
    assert "['control_before', *native_cases, *candidate.CONFIGS, 'control_after']" in changed
    assert 'transpose(1, 2).contiguous()' in changed
    assert 'native_cases = {}' in changed
    assert candidate.CONFIGS=={'unit_scale':(64,64,8,512,False)}
