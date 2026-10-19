import ast
from pathlib import Path
import types
import unittest

HERE=Path(__file__).resolve().parent
source='class Methods:\n'+(HERE/'python_methods.inc').read_text()
class Tensor:
    counter=0
    def __init__(self,shape,dtype='bf16',stride=None):
        self.shape=shape;self.num_dims=len(shape);self.dtype=dtype
        self.stride=stride or ((shape[1],1) if len(shape)==2 else (1,))
        Tensor.counter+=1;self.guid=Tensor.counter
class Graph:
    def __init__(self):self.calls=[]
    def customized(self,*args):self.calls.append(('customized',args))
    def register_task(self,*args):self.calls.append(('registered',args))
class TB:
    def __init__(self,desc):self.desc=desc;self.inputs=[]
    def new_input(self,*args):self.inputs.append(args)
namespace={'TBGraph':TB,'CyTBGraph':lambda *args:args,'bfloat16':'bf16','int64':'i64'}
exec(compile(ast.parse(source),'<staged MPK methods>','exec'),namespace)

class Registration(unittest.TestCase):
    def obj(self,cc=89):
        o=namespace['Methods']();o.target_cc=cc;o.kn_graph=Graph();return o
    def test_weighted_norm_both_targets(self):
        for cc in [89,120]:
            o=self.obj(cc);o.gemma4_rmsnorm_layer(Tensor((8,256)),Tensor((256,)),Tensor((8,256)))
            _,args=o.kn_graph.calls[-1]
            self.assertEqual(args[1:],('gemma4_rmsnorm',[0,256,1]))
            self.assertEqual(args[0].desc[0],(8,1,1))
            self.assertEqual(args[0].inputs[0][1],(0,-1,-1))
    def test_weightless_norm(self):
        o=self.obj();o.gemma4_rmsnorm_layer(Tensor((1,512)),None,Tensor((1,512)))
        self.assertEqual(o.kn_graph.calls[-1][1][1:],('gemma4_rmsnorm',[1,512,1]))
    def test_rope_actual_dims_both_targets(self):
        for cc in (89,120):
            for dim in (256,512):
                o=self.obj(cc);o.gemma4_rope_layer(Tensor((1,8*dim)),Tensor((32768,dim)),Tensor((1,),'i64'),Tensor((1,8*dim)),dim)
                self.assertEqual(o.kn_graph.calls[-1][1][1:],('gemma4_rope',[2,dim,8]))
    def test_bad_norm_before_customization(self):
        for inp,w,out in [(Tensor((1,1536),'fp32'),Tensor((1536,)),Tensor((1,1536))),
                          (Tensor((1,1536)),Tensor((1536,),stride=(2,)),Tensor((1,1536))),
                          (Tensor((1,17)),None,Tensor((1,17)))]:
            o=self.obj()
            with self.assertRaises(ValueError):o.gemma4_rmsnorm_layer(inp,w,out)
            self.assertEqual(o.kn_graph.calls,[])
    def test_bad_rope_before_customization(self):
        x=Tensor((1,4096));cache=Tensor((32768,512));pos=Tensor((1,),'i64');y=Tensor((1,4096))
        for args in [(x,cache,pos,x,512),(x,Tensor((100,512)),pos,y,512),(x,cache,Tensor((1,),'i32'),y,512),(x,cache,pos,y,128)]:
            o=self.obj()
            with self.assertRaises(ValueError):o.gemma4_rope_layer(*args)
            self.assertEqual(o.kn_graph.calls,[])
    def test_callbacks_are_device_and_have_rounding(self):
        text=(HERE/'gemma4_primitives.cuh').read_text()
        self.assertNotIn('__global__',text.replace('// Candidate MPK worker callbacks: no __global__ launch or host fallback.',''))
        self.assertIn('T normalized = T(__fmul_rn(',text)
        self.assertIn('static_cast<float>(normalized)',text)
        self.assertIn('int left = head * HEAD_DIM + pair, right = left + HEAD_DIM / 2;',text)
        self.assertNotIn('weight + 1',text)

if __name__=='__main__':unittest.main()
