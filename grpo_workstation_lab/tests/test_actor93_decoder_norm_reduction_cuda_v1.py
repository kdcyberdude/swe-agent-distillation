import ast
import hashlib
import json
from pathlib import Path
import sys
import unittest

import torch

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import actor93_decoder_norm_reduction_cuda_v1 as candidate


class SourceChecks(unittest.TestCase):
    def test_literal_bodies_and_call_ABIs(self):
        proof=json.loads((LAB/'reports/actual93_retained_casts_and_unweighted_V_source_CPU_v1.json').read_text())
        kernels=proof['bound_artifact_variants'][1]['artifacts'][0]['kernels']
        for name in ('triton_red_fused_add_rms_norm_0','triton_red_fused_add_mul_rms_norm_2'):
            tree=ast.parse((LAB/f'adapters/actor93_{name}_kernel_v1.py').read_text())
            function=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
            expected=next(k for k in kernels if k['name']==name)
            self.assertEqual(hashlib.sha256(ast.dump(ast.Module(body=function.body,type_ignores=[]),include_attributes=False).encode()).hexdigest(),expected['body_ast_sha256'])
        run=ast.parse(Path(candidate.__file__).read_text())
        calls=[n for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Subscript)]
        self.assertEqual([len(n.args) for n in calls],[8,12])
        self.assertTrue(all(any(k.arg=='enable_fp_fusion' and k.value.value is False for k in n.keywords) for n in calls))

    def test_actual_saved_rows_and_CPU_BF16_formula_boundaries(self):
        path=LAB/'experiments/MATCHEDCASTNORMTWOCASEWORLD3V3/rank_0_actor93_weighted361_only_selected_two_head_rows.pt'
        saved=torch.load(path,map_location='cpu',weights_only=True)
        self.assertEqual(tuple(saved['head_rows'].shape),(2,5376));self.assertEqual(saved['head_rows'].dtype,torch.bfloat16)
        self.assertEqual([(r['segment_index'],r['action_index']) for r in saved['rows']],[(0,44),(13,7)])
        x=saved['head_rows'];ones=torch.ones(5376,dtype=torch.bfloat16)
        pre,layer,following=candidate.formulas(x,x,x,ones,ones,ones,ones,torch.ones(1,dtype=torch.bfloat16))
        self.assertTrue(all(v.dtype==torch.bfloat16 and v.shape==x.shape and torch.isfinite(v).all() for v in (pre,layer,following)))
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
