import ast
import inspect

import pytest
import torch

from benchmarks.training_perf import large_sft_two_stage_mm as mm
from benchmarks.training_perf import large_sft_two_stage_probe as probe


@pytest.mark.parametrize('factor',[1.,2.**-40,0.])
def test_scale_preserves_represented_bf16_range_without_converting_weight(factor):
    torch.manual_seed(71)
    value = (torch.randn(1,13,67)*factor).bfloat16()
    stamp = value.clone()
    scale = mm.operand_scale(torch,value)
    assert torch.isfinite(scale) and scale > 0
    converted = (value.float()*scale).half().float()/scale
    assert torch.equal(converted,value.float())
    assert torch.equal(value,stamp)


def test_source_resets_half_partial_and_promotes_before_outer_accumulation():
    tree = ast.parse(mm.SOURCE)
    loop, = [node for node in ast.walk(tree) if isinstance(node,ast.For)]
    partial, = [node for node in loop.body if isinstance(node,ast.Assign)
                and node.targets[0].id == 'partial']
    assert ast.unparse(partial.value.args[2]) == 'tl.zeros((BM, NN), tl.float16)'
    assert ast.unparse(partial.value.keywords[0].value) == 'tl.float16'
    assert 'accumulator = accumulator + partial.to(tl.float32)' in ast.unparse(loop)
    assert 'allow_fp16_accumulation' not in inspect.getsource(mm)


def test_probe_preserves_selected_fp64_inputs_and_fixed_native_gradient_gates():
    source = inspect.getsource(probe.parent.parent.run)
    result = probe.render_run(source)
    assert "reference = inputs[:,selected].double() @ weight.double().T" in result
    assert "gradient_reference = incoming[:,selected].double() @ weight.double()" in result
    assert "for m in (gradient_check,checks['native_gradient_FP64'])" in result
    assert "m['max_representation_excess_over_RMS'] <= .02" in result
    assert 'tile=plan[\'tile\']' in result


def test_ptx_gate_accepts_rounding_modifiers_and_requires_both_stages():
    mma = 'mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16'
    for addition in ('add.f32','add.rn.f32','add.rn.ftz.f32','add.rn.f32x2'):
        assert probe.arithmetic_present(mma+'; '+addition+' %f1, %f2, %f3;')
    assert not probe.arithmetic_present(mma)
    assert not probe.arithmetic_present('add.rn.f32 %f1, %f2, %f3;')
    assert not probe.arithmetic_present(mma+'; add.rn.f16x2 %r1, %r2, %r3;')
