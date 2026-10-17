"""Standard-library descriptor/API tests; no Torch, CUDA or runtime substitute claim."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from bind_graph import bind
from native_control import native_control
HERE=Path(__file__).parent
class Tensor:
    def __init__(self,shape,dtype,guid):self.shape=shape;self.dtype=dtype;self.stride=(shape[1],1);self.guid=guid;self.base_guid=0
class Graph:
    def __init__(self,*a):self.inputs=[]
    def new_input(self,*a):self.inputs.append(a)
class KN:
    def customized(self,values,tb):self.values=values
    def register_task(self,tb,name,params):self.name=name;self.params=params
class Runtime:
    target_cc=89;mode='onepass';_is_compiled=False
    def __init__(self):self.kn_graph=KN()
class RegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns=dict(uint8='U8',float32='F32',bfloat16='BF16',TBGraph=lambda g:g,CyTBGraph=Graph)
        exec('class Methods:\n'+(HERE/'python_method.inc').read_text(),ns)
        Runtime.qwen_original_fp8_n64_layer=ns['Methods'].qwen_original_fp8_n64_layer
    def values(self,k):return [Tensor(shape,dtype,i+1) for i,(shape,dtype) in enumerate([((5,k),'U8'),((64,k),'U8'),((5,k//128),'F32'),((1,k//128),'F32'),((5,64),'BF16')])]
    def test_actual_builder_five_buffers_four_inputs_one_output(self):
        for k in (128,17408):
            r=Runtime();r.qwen_original_fp8_n64_layer(*self.values(k))
            self.assertEqual(r.kn_graph.name,'qwen.original-fp8-block128-n64/v1');self.assertEqual(r.kn_graph.params,[5,64,k]);self.assertTrue(r._qwen_original_fp8_n64)
    def test_layout_and_alias_rejected_before_graph(self):
        v=self.values(128);v[2].stride=(2,1)
        with self.assertRaises(ValueError):Runtime().qwen_original_fp8_n64_layer(*v)
        v=self.values(128);v[-1].base_guid=v[0].guid
        with self.assertRaises(ValueError):Runtime().qwen_original_fp8_n64_layer(*v)
        v=self.values(128);v[0].dtype='genericFP8'
        with self.assertRaises(ValueError):Runtime().qwen_original_fp8_n64_layer(*v)
    def test_CPP_task128_fourinput_oneoutput_and_guarded_header(self):
        p=(HERE/'task128.patch').read_text()
        self.assertIn('std::make_tuple(4,1,TASK_QWEN_ORIGINAL_FP8_N64',p)
        self.assertIn('TASK_QWEN_ORIGINAL_FP8_N64 = 128',p)
        self.assertIn('#ifdef MPK_QWEN_ORIGINAL_FP8_N64',p)
        self.assertIn('type::DT_UINT8',p);self.assertIn('qwen_original_fp8_v5::projection_n64<5,',p)
    def native_values(self):
        torch=SimpleNamespace(float8_e4m3fn='E4M3',float32='F32',bfloat16='BF16',uint8='U8');dev=SimpleNamespace(type='cuda')
        class NativeTensor:
            def __init__(self,shape,dtype,ptr):self.shape=shape;self.dtype=dtype;self.device=dev;self.ptr=ptr
            def is_contiguous(self):return True
            def data_ptr(self):return self.ptr
            def untyped_storage(self):return self
            def view(self,dtype):return SimpleNamespace(original=self,dtype=dtype)
        return torch,[NativeTensor(s,t,p) for s,t,p in [((5,128),'E4M3',4),((64,128),'E4M3',8),((5,1),'F32',12),((1,1),'F32',16),((5,64),'BF16',20)]]
    def test_native_control_preserves_original_API_block_and_buffers(self):
        torch,values=self.native_values();calls=[]
        def mm(*args):calls.append(args);return 'nativeOutput'
        self.assertEqual(native_control(torch,*values,mm),'nativeOutput')
        self.assertEqual(calls,[(*values[:4],[128,128],'BF16')])
    def test_binding_uses_bit_views_and_no_quantizer(self):
        torch,values=self.native_values();r=Runtime();attached=[]
        r.attach_input=lambda value,name: attached.append((value,name)) or value
        r.qwen_original_fp8_n64_layer=lambda *args:setattr(r,'args',args)
        bind(r,torch,*values)
        self.assertIs(r.args[0].original,values[0]);self.assertIs(r.args[1].original,values[1]);self.assertEqual(len(attached),5)
if __name__=='__main__':unittest.main()
