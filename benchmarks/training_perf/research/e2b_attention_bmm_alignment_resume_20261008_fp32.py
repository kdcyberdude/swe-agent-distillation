"""Default-off FP32/split-K contraction screen on actual global AV and dQ heads."""
import ast
import json
from pathlib import Path
import sys

import e2b_attention_bmm_alignment_resume_20261008_operation as original

HERE, ROOT = original.HERE, original.ROOT
PREP = HERE / 'e2b-attention-bmm-alignment-resume-20261008-fp32-preparation-v1.json'
NAMES = ('forward-AV', 'backward-QK-1')
POLICY = {**original.POLICY, 'padding': [], 'candidate_splitK': [1, 4, 16],
          'FP32_input_mm_TF32': False, 'split_partial_dtype': 'FP32', 'split_sum_dtype': 'FP64'}


def guard_owned_modules(plan):
    prefixes = [ROOT / relative for relative in ('benchmarks/training_perf', 'benchmarks/gpu_setup', 'grpo_workstation_lab')]
    inventory = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if not any(path.is_relative_to(prefix) for prefix in prefixes):
            continue
        digest = original.sha(path)
        original.require(plan['source_sha256'].get(str(path)) == digest,
                         'Actual imported owned module is not source-pinned: ' + name + ':' + str(path))
        inventory[name] = dict(path=str(path), sha256=digest)
    return inventory


def f32_mm(a, b, splits):
    import torch
    original.require(splits in (1, 4, 16) and not torch.backends.cuda.matmul.allow_tf32
                     and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                     and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                     'Original precision flags and FP32 candidate scope')
    af, bf = a.float(), b.float()  # Exact representation of the same retained BF16 inputs.
    if splits == 1:
        return torch.mm(af, bf).to(torch.bfloat16)
    result = torch.zeros((a.shape[0], b.shape[1]), device=a.device, dtype=torch.float64)
    k = a.shape[1]
    for index in range(splits):
        begin, end = index * k // splits, (index + 1) * k // splits
        partial = torch.mm(af[:, begin:end], bf[begin:end, :])
        original.require(partial.dtype == torch.float32, 'FP32 partial contraction required')
        result.add_(partial.double())
    return result.to(torch.bfloat16)


def source():
    raw = Path(original.__file__).read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    code = ast.get_source_segment(raw, node)
    patches = [
        ('    from e2b_query_tiled_attention_readout_resume_20261008 import summarize\n',
         '    from e2b_query_tiled_attention_readout_resume_20261008 import summarize\n'
         '    import e2b_gelu_product_backward_readout_resume_20261008\n'
         '    import sft31_sdpa_fp64_reference_v1\n'
         '    import sft31_attention_tail_audit_v1\n'
         '    owned_modules = guard_owned_modules(plan)\n'
         '    write(output / "owned-module-inventory-before-arithmetic.json", owned_modules)\n'),
        ("            def native_bmm_onehead():\n                return torch.bmm(a.unsqueeze(0), b.unsqueeze(0))[0]\n\n", ''),
        ("            require(padding_shape(a.shape, b.shape, 8) == padding_shape(a.shape, b.shape, 16),\n"
         "                    'The observed 7437 extents give identical alignment8/16 shapes')\n", ''),
        ("            candidates = (('native_bmm_onehead', native_bmm_onehead), ('padding8_mm', lambda: padded(8)))\n",
         "            candidates = (('FP32_input_mm', lambda: f32_mm(a, b, 1)),\n"
         "                          ('FP32_splitK4_F64_sum', lambda: f32_mm(a, b, 4)),\n"
         "                          ('FP32_splitK16_F64_sum', lambda: f32_mm(a, b, 16)))\n"),
        ("            screened['padding16_mm'] = dict(status='IDENTICAL_SHAPE_AND_ARITHMETIC_ALIAS', measured_arm='padding8_mm',\n"
         "                                            identical_padded_shapes=padding_shape(a.shape, b.shape, 16))\n", ''),
        ("schema='e2b_attention_bmm_alignment_operation_v1'", "schema='e2b_attention_bmm_alignment_FP32_operation_v1'"),
        ("            actual_uncaptured_heads_repeated=False, controlled_timing=False,\n",
         "            owned_modules_before_arithmetic=owned_modules, owned_modules_at_exit=guard_owned_modules(plan),\n"
         "            precision_flags_false_during_arithmetic_source_guarded=True,\n"
         "            actual_uncaptured_heads_repeated=False, controlled_timing=False,\n"),
    ]
    start = code.index('            def padded(alignment):')
    stop = code.index('            def timing(function):', start)
    patches.insert(2, (code[start:stop], ''))
    for before, after in patches:
        original.require(code.count(before) == 1, 'Exact original operation seam changed')
        code = code.replace(before, after, 1)
    return code


def run(plan, output):
    def cases(binding):
        rows = original.capture_cases(binding)
        return [row for name in NAMES for row in rows if row['name'] == name]

    namespace = {**vars(original), '__file__': str(Path(__file__).resolve()), 'PREP': PREP,
                 'NAMES': NAMES, 'POLICY': POLICY, 'capture_cases': cases,
                 'guard_owned_modules': guard_owned_modules, 'f32_mm': f32_mm}
    exec(compile(source(), __file__ + ':original-envelope-FP32-candidates', 'exec'), namespace)
    return namespace['run'](plan, output)


if __name__ == '__main__':
    parser = original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output, 'Exact root plan and fresh output required')
        run(args.plan, args.output)
