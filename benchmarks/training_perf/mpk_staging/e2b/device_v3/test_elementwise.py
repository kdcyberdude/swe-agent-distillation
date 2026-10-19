import ast
import importlib.util
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
old=HERE.parent/'device/test_registration.py'
spec=importlib.util.spec_from_file_location('primitive_tests',old)
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
ns={'TBGraph':u.TB,'CyTBGraph':lambda *a:a,'bfloat16':'bf16','float32':'fp32','int64':'i64'}
methods='class Methods:\n'+(HERE/'python_elementwise.inc').read_text()+'\n'+(HERE/'python_linear.inc').read_text()
exec(compile(ast.parse(methods),'<actual staged methods>','exec'),ns)
spec=importlib.util.spec_from_file_location('lowerer',HERE/'lowerer.py')
l=importlib.util.module_from_spec(spec);spec.loader.exec_module(l)
T=u.Tensor
class BuilderAPI(unittest.TestCase):
    def obj(self,cc=89):
        o=ns['Methods']();o.target_cc=cc;o.kn_graph=u.Graph();return o
    def test_real_model_unary_dimensions(self):
        for mode,n,aux,iw in [(2,262144,0,262144),(3,262144,0,262144),(4,262144,0,262144),
                             (5,256,0,256),(6,6144,0,12288),(6,12288,0,24576),(8,256,8704,8960)]:
            o=self.obj();o.gemma4_elementwise_layer(mode,T((1,iw)),T((1,n)),aux=aux)
            self.assertEqual(o.kn_graph.calls[-1][1][1:],('gemma4_elementwise',[mode,n,aux]))
    def test_real_lookup_contract(self):
        for n,aux in [(1536,-262144),(8960,262144)]:
            o=self.obj();o.gemma4_elementwise_layer(7,T((1,),'i64'),T((1,n)),T((262144,n)),aux)
            self.assertEqual(o.kn_graph.calls[-1][1][1:],('gemma4_elementwise',[7,n,aux]))
    def test_original_scalar_dtype_preserved(self):
        for dtype,aux in [('bf16',0),('fp32',1)]:
            o=self.obj();o.gemma4_elementwise_layer(9,T((1,1536)),T((1,1536)),T((1,),dtype),aux)
            self.assertEqual(o.kn_graph.calls[-1][1][-1],[9,1536,aux])
    def test_rejection_before_graph_mutation(self):
        cases=[(8,T((1,8960)),T((1,256)),None,8800),
               (6,T((1,6144)),T((1,6144)),None,0),
               (9,T((1,1536)),T((1,1536)),T((1,),'fp32'),0),
               (7,T((1,),'i64'),T((1,1536)),T((262144,1536)),1)]
        for args in cases:
            o=self.obj()
            with self.assertRaises(ValueError):o.gemma4_elementwise_layer(*args)
            self.assertEqual(o.kn_graph.calls,[])
    def test_real_model_dense_tiles(self):
        for cc in (89,120):
            for n,k in [(256,1536),(8960,1536),(6144,1536),(24576,1536),(1536,12288),(262144,1536)]:
                o=self.obj(cc);o.gemma4_linear_layer(T((1,k)),T((n,k)),T((1,n)))
                self.assertEqual(o.kn_graph.calls[-1][1][1],'linear')
                self.assertEqual(o.kn_graph.calls[-1][1][0].desc[0],(n//64,1,1))
    def test_lowerer_no_placeholder_runtime(self):
        with self.assertRaisesRegex(NotImplementedError,'missing exact MPK API'):
            l.E2BLowerer(object(),{},'bf16','fp32',lambda *a:None,lambda *a:None)
    def test_source_has_materialized_gelu_intermediate(self):
        text=(HERE/'gemma4_elementwise.cuh').read_text()
        self.assertIn('T gate=gemma4_gelu_tanh(a[i]);',text)
        self.assertIn('float(gate),float(a[N+i])',text)
        self.assertNotIn('silu',text.lower())
        self.assertIn('AUX==1',text)

if __name__=='__main__':unittest.main()
