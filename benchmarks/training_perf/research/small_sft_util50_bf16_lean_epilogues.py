"""Native BF16/F32 MLP GEMMs with fused native-order BF16 activation boundaries."""
import importlib.util
from pathlib import Path

p = Path(__file__).with_name('small_sft50_fused_gate.py')
spec = importlib.util.spec_from_file_location('bf16_gate_epilogue', p)
gate = importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)


def product(torch, inputs, weight):
    assert inputs.dtype == weight.dtype == torch.bfloat16
    return torch.nn.functional.linear(inputs, weight)


def middle(torch, g, u):
    result = torch.empty_like(g)
    gate._kernel[((g.numel()+511)//512,)](g, u, g, result, g, u, g.numel(), False, 512,
                                        enable_fp_fusion=False)
    return result


def finish(torch, result):
    return result


def input_vjp(torch, x, incoming, wg, wu, wd):
    g, u = product(torch, x, wg), product(torch, x, wu)
    dm = product(torch, incoming, wd.T)
    dg, du = g, u  # Elementwise kernel consumes each original element before overwriting it.
    gate._kernel[((g.numel()+511)//512,)](g, u, dm, g, dg, du, g.numel(), True, 512,
                                        enable_fp_fusion=False)
    del dm
    return product(torch, dg, wg.T) + product(torch, du, wu.T)


def forward(torch, x, wg, wu, wd):
    return product(torch, middle(torch, product(torch, x, wg), product(torch, x, wu)), wd)
