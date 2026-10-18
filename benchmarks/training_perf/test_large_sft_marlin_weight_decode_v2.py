import ast
from pathlib import Path

import numpy as np
import torch

from benchmarks.training_perf import large_sft_marlin_weight_decode_v2 as worker


def test_fixed_bit_axes_invert_primary_reference_at_every_tile_coordinate():
    path=Path(__file__).parents[1]/'.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils_test.py'
    tree=ast.parse(path.read_text());names={'get_weight_perm','marlin_permute_weights'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==2
    scope=dict(torch=torch,np=np,GPTQ_MARLIN_TILE=16)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path)+':primary_reference','exec'),scope)
    expected=torch.arange(1024).reshape(64,16)
    shuffled=scope['marlin_permute_weights'](expected.T.contiguous(),16,64,scope['get_weight_perm'](4,False))
    restored=shuffled.reshape(*([2]*10)).permute(worker.TILE_AXES).reshape(64,16)
    assert torch.equal(restored,expected)


def test_real_kernel_uses_the_qualified_fixed_axes():
    tree=ast.parse(Path(worker.__file__).read_text())
    axes=[ast.literal_eval(n.args[1]) for n in ast.walk(tree) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Attribute) and n.func.attr=='permute']
    assert axes==[worker.TILE_AXES]
