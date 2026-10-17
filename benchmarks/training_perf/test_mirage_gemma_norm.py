"""Real Mirage frontend/C++ tests; run in the isolated built environment."""
from types import SimpleNamespace
import json
import re

import pytest

mi = pytest.importorskip("mirage")
from mirage.mpk.persistent_kernel import PersistentKernel


def inputs(hidden, target, *, batch=1, strides=None, dtype=None):
    owner = SimpleNamespace(target_cc=target, kn_graph=mi.new_kernel_graph())
    x = PersistentKernel.new_tensor(owner, (batch, hidden), strides=strides,
                                    dtype=dtype or mi.bfloat16, name="x")
    weight = PersistentKernel.new_tensor(owner, (hidden,), dtype=mi.bfloat16, name="weight")
    output = PersistentKernel.new_tensor(owner, (batch, hidden), dtype=mi.bfloat16, name="output")
    return owner, x, weight, output


@pytest.mark.parametrize("hidden,target,batch", [(1536, 89, 1), (1536, 120, 6),
                                               (5376, 89, 6), (5376, 120, 1)])
def test_real_codegen_selects_gemma_cast_mode(hidden, target, batch):
    owner, x, weight, output = inputs(hidden, target, batch=batch)
    PersistentKernel.gemma_rmsnorm_layer(owner, x, weight, output)
    result = owner.kn_graph.generate_task_graph(1, 0)
    assert f"rms_norm_impl<bfloat16, 1, {hidden}, true>" in selected_norm_code(result, "x")


def test_padded_rows_are_rejected_before_task_registration():
    owner, x, weight, output = inputs(1536, 120, batch=2, strides=(1544, 1))
    with pytest.raises(ValueError, match="contiguous"):
        PersistentKernel.gemma_rmsnorm_layer(owner, x, weight, output)


def test_implicit_dtype_conversion_is_rejected():
    owner, x, weight, output = inputs(1536, 120, dtype=mi.float16)
    with pytest.raises(ValueError, match="represented BF16"):
        PersistentKernel.gemma_rmsnorm_layer(owner, x, weight, output)


def test_legacy_rmsnorm_codegen_keeps_original_mode():
    owner, x, weight, output = inputs(1536, 89)
    PersistentKernel.rmsnorm_layer(owner, x, weight, output, (1, 1, 1), (128, 1, 1))
    result = owner.kn_graph.generate_task_graph(1, 0)
    code = selected_norm_code(result, "x")
    assert "rms_norm_impl<bfloat16, 1, 1536>(" in code
    assert "rms_norm_impl<bfloat16, 1, 1536, true>" not in code


def selected_norm_code(result, input_name):
    # Mirage emits every globally cached variant, including unused ones.
    # Inspect the variant selected by this task's serialized graph instead.
    task = next(t for t in json.loads(result["json_file"])["all_tasks"]
                if t["inputs"] and t["inputs"][0]["base_ptr"] == input_name)
    branch = re.search(
        rf"task_desc->task_type == TASK_RMS_NORM && task_desc->variant_id == {task['variant_id']}\) \{{(.*?)\n  \}}",
        result["cuda_code"], re.S)
    assert branch is not None
    return branch.group(1)


def test_mixed_graph_dispatches_distinct_rounding_modes():
    owner, x, weight, output = inputs(1536, 89)
    PersistentKernel.gemma_rmsnorm_layer(owner, x, weight, output)
    final = PersistentKernel.new_tensor(owner, (1, 1536), dtype=mi.bfloat16, name="final")
    PersistentKernel.rmsnorm_layer(owner, output, weight, final, (1, 1, 1), (128, 1, 1))
    result = owner.kn_graph.generate_task_graph(1, 0)
    assert "rms_norm_impl<bfloat16, 1, 1536, true>" in selected_norm_code(result, "x")
    assert "rms_norm_impl<bfloat16, 1, 1536>(" in selected_norm_code(result, "output")
