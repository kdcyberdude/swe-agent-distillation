"""Native source contracts, represented rounding and actual Python API guards."""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest
from prepare import HEADER, PYTHON, bf16, native_policy, rounding_counterexample, variants

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('original_primitive_fixtures', HERE.parent / 'device/test_registration.py')
fixtures = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixtures)


def methods():
    _, new = variants()
    tree = ast.parse(new[PYTHON])
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'gemma4_elementwise_layer')
    cls = ast.ClassDef(name='Methods', bases=[], keywords=[], body=[node], decorator_list=[])
    namespace = dict(TBGraph=fixtures.TB, CyTBGraph=lambda *a: a, bfloat16='bf16', float32='fp32', int64='i64')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), 'actual_candidate_API', 'exec'), namespace)
    obj = namespace['Methods'](); obj.target_cc = 120; obj.kn_graph = fixtures.Graph()
    return obj


class Tests(unittest.TestCase):
    def test_eight_actual_emitted_kernels_keep_FP32_before_up_multiply(self):
        self.assertEqual(len(native_policy()), 8)
        self.assertNotIn('torch', sys.modules)

    def test_rounding_policy_changes_represented_output_and_inputs_are_BF16(self):
        example = rounding_counterexample()
        self.assertNotEqual(example['staged_result'], example['fused_result'])
        for key in ('represented_BF16_gate', 'represented_BF16_up'):
            self.assertEqual(bf16(example[key]), example[key])

    def test_new_actual_API_accepts_both_model_widths_and_preserves_mode6(self):
        for mode in (6, 10):
            for n in (6144, 12288):
                obj = methods(); obj.gemma4_elementwise_layer(mode, fixtures.Tensor((1, 2 * n)), fixtures.Tensor((1, n)))
                self.assertEqual(obj.kn_graph.calls[-1][1][-1], [mode, n, 0])

    def test_wrong_mode10_shape_or_aux_rejects_before_graph_mutation(self):
        for width, n, aux in ((6144, 6144, 0), (512, 256, 0), (12288, 6144, 1)):
            obj = methods()
            with self.assertRaises(ValueError):
                obj.gemma4_elementwise_layer(10, fixtures.Tensor((1, width)), fixtures.Tensor((1, n)), aux=aux)
            self.assertEqual(obj.kn_graph.calls, [])

    def test_original_staged_task_unchanged_and_new_helper_has_no_early_BF16_cast(self):
        old, new = variants()
        block = '      if constexpr(MODE==6) {\n        T gate=gemma4_gelu_tanh(a[i]);\n        out[i]=T(__fmul_rn(float(gate),float(a[N+i])));\n      }'
        self.assertIn(block, old[HEADER]); self.assertIn(block, new[HEADER])
        helper = (HERE / 'gemma4_compiled_gelu.cuh').read_text()
        self.assertIn('__fmaf_rn(cube, 0.044715f, x)', helper)
        self.assertNotIn('bfloat16', helper)
        self.assertNotIn('T(', helper)


if __name__ == '__main__': unittest.main()
