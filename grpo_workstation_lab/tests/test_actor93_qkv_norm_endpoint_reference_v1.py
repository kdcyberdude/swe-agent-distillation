from pathlib import Path
import ast
import sys
import unittest
import torch

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import actor93_qkv_norm_endpoint_extract_CPU_v1 as extract
import actor93_qkv_norm_endpoint_reference_v1 as candidate

class EndpointChecks(unittest.TestCase):
    def test_literal_reduction_and_pointwise_dependency_slices(self):
        expected,proof=extract.extracted_functions()
        saved=ast.parse((LAB/'adapters/actor93_qkv_norm_endpoint_kernels_v1.py').read_text())
        actual=[fn for fn in saved.body if isinstance(fn,ast.FunctionDef)]
        self.assertEqual([ast.dump(fn,include_attributes=False) for fn in expected],[ast.dump(fn,include_attributes=False) for fn in actual])
        self.assertEqual([p['width'] for p in proof],[256,512])
        for fn in actual:
            if 'weighted' not in fn.name:continue
            stores=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='store']
            self.assertEqual([n.args[1].id for n in stores],['tmp14','tmp37','tmp76','tmp99'])
            self.assertNotIn('device_assert',ast.unparse(fn))
            self.assertEqual(sum(isinstance(n,ast.Name) and n.id=='in_ptr4' and isinstance(n.ctx,ast.Load) for n in ast.walk(fn)),0)

    def test_exact_pack_addresses_scale_contract_and_no_GPU_import(self):
        for dim,kvheads in ((256,16),(512,4)):
            for kind,heads,start in [('q_norm',32,0),('k_norm',kvheads,32*dim),('v_norm',kvheads,(32+kvheads)*dim)]:
                values=torch.arange(3*heads*dim).reshape(1,3,heads,dim).to(torch.bfloat16)
                weight=None if kind=='v_norm' else torch.ones(dim,dtype=torch.bfloat16)
                packed=candidate.packed_chunk(values,weight,'layer.'+kind)
                self.assertTrue(torch.equal(packed[:,start:start+heads*dim],values.reshape(3,heads*dim)))
                self.assertEqual(int(torch.count_nonzero(packed[:,:start])),0)
                self.assertEqual(int(torch.count_nonzero(packed[:,start+heads*dim:])),0)
                with self.assertRaisesRegex(RuntimeError,'GPU-only'):candidate.native_reference(values,weight,kind)
                with self.assertRaises(RuntimeError):candidate.packed_chunk(values.float(),weight,kind)
        self.assertNotIn('actor93_qkv_norm_endpoint_kernels_v1',sys.modules)
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
