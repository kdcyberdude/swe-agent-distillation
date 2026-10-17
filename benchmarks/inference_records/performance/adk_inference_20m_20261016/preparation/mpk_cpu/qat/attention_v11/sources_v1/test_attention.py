import ast,json,math,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from contract import geometry,head,online_scalar,bf16
HERE=Path(__file__).parent;ROOT=HERE.parents[4]
class Descriptor:
    def __init__(self,shape,guid,dtype='BF16',base=0,offset=0):
        self.shape=shape;self.dtype=dtype;self.guid=guid;self.base_guid=base;self.view_offset=offset
        stride=[];n=1
        for d in reversed(shape):stride.append(n);n*=d
        self.stride=tuple(reversed(stride))
class TB:
    def __init__(self,*args):pass
    def new_input(self,*args):pass
class Tests(unittest.TestCase):
    def config(self):return json.loads((ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json').read_text())
    def test_actual_config_all60_owner_geometry(self):
        c=self.config();rows=[geometry(c,i,32767) for i in range(60)]
        self.assertEqual([r['owner'] for r in rows],list(range(60)));self.assertEqual({r['NK'] for r in rows},{4,16})
        for r in rows:self.assertEqual(r['first'],31744 if r['window'] else 0)
        with self.assertRaises(ValueError):geometry(c,0,32768)
    def test_GQA_mapping(self):
        self.assertEqual([head(16,i) for i in range(32)],[i//2 for i in range(32)])
        self.assertEqual([head(4,i) for i in range(32)],[i//8 for i in range(32)])
    def test_actual_native_tile_predicate(self):
        source=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/attention/ops/triton_unified_attention.py'
        tree=ast.parse(source.read_text());functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('_is_gemma3_attention','_get_tile_size')];ns={};exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),ns)
        self.assertEqual(ns['_get_tile_size'](256,1024,2,False),32);self.assertEqual(ns['_get_tile_size'](512,0,2,False),16)
    def methods(self):
        ns={'int64':'I64','bfloat16':'BF16','TBGraph':lambda x:x,'CyTBGraph':TB}
        guards=ROOT/'benchmarks/training_perf/mpk_staging/hardware/gemma_attention_v3/python_guards.py'
        exec(guards.read_text(),ns);exec('class M:\n'+(HERE/'python.inc').read_text(),ns);m=ns['M']();m.target_cc=120
        m._gemma4_byte_span=ns['_gemma4_byte_span'].__get__(m);m._gemma4_disjoint=ns['_gemma4_disjoint'].__get__(m)
        calls=[];m.kn_graph=SimpleNamespace(customized=lambda *a:calls.append(('custom',a)),register_task=lambda *a:calls.append(('register',a)));return m,calls
    def tensors(self):return [Descriptor((32,256),1),Descriptor((32768,16,256),2),Descriptor((32768,16,256),3),Descriptor((1,),4,'I64'),Descriptor((32,256),5)]
    def test_actual_API_metadata_and_wrong_topology_no_mutation(self):
        m,calls=self.methods();t=self.tensors()
        with self.assertRaises(NotImplementedError):m.gemma31b_gqa_attention_layer(*t,256,16,1024,'unknown3d')
        self.assertEqual(calls,[]);m.gemma31b_gqa_attention_layer(*t,256,16,1024,'triton-2d-tile32');self.assertEqual(calls[-1][1][-1],[256,16,1024,1])
    def test_alias_dtype_and_cache_shape_rejected_before_graph(self):
        for kind in ('alias','dtype','shape'):
            m,calls=self.methods();t=self.tensors()
            if kind=='alias':t[-1]=Descriptor((32,256),6,base=1)
            elif kind=='dtype':t[0].dtype='FP16'
            else:t[1]=Descriptor((32768,1,256),2)
            with self.assertRaises(ValueError):m.gemma31b_gqa_attention_layer(*t,256,16,1024,'triton-2d-tile32')
            self.assertEqual(calls,[])
    def test_unnormalized_BF16_probability_boundary(self):
        value=online_scalar([0.,-.11],[1.,7.],32);p=math.exp(-.11)
        self.assertAlmostEqual(value,(1+bf16(p)*7)/(1+p))
        self.assertNotEqual(value,bf16(1/(1+p))+bf16(p/(1+p))*7)
    def test_source_boundaries_and_guards(self):
        source=(HERE/'gemma31b_attention.cuh').read_text()
        self.assertIn('type::bfloat16_t(probabilities[s])',source);self.assertIn('accumulator[j]/denominator',source)
        self.assertIn('head/(32/NK)',source);self.assertIn('p<0||p>=32768',source);self.assertIn('__threadfence()',source)
if __name__=='__main__':unittest.main()
