import ast
import csv
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from bind_graph import bind
from native_control import native_tile
from admitted_screen import errors,trace_gate

HERE=Path(__file__).parent
class Tensor:
    next_guid=1
    def __init__(self,shape,dtype='bf16',stride=None):
        self.shape=shape;self.dtype=dtype;self.stride=stride or (shape[1],1)
        self.guid=Tensor.next_guid;Tensor.next_guid+=1;self.base_guid=0
class Graph:
    def __init__(self):self.calls=[]
    def customized(self,*args):self.calls.append(('customized',args))
    def register_task(self,*args):self.calls.append(('task',args))
class TB:
    def __init__(self,shape):self.shape=shape
    def new_input(self,*args):pass
ns=dict(TBGraph=TB,CyTBGraph=lambda *args:args,bfloat16='bf16',int32='i32')
exec(compile(ast.parse('class Methods:\n'+(HERE/'python_method.inc').read_text()),'<actual staged Task126 method>','exec'),ns)


class RegistrationTests(unittest.TestCase):
    def method(self,cc=89):
        obj=ns['Methods']();obj.target_cc=cc;obj.kn_graph=Graph();return obj
    def tensors(self):return [Tensor((1,128)),Tensor((64,16),'i32'),Tensor((64,4)),Tensor((1,64))]
    def test_both_actual_target_methods_register_three_inputs_one_output(self):
        for cc in (89,120):
            obj=self.method(cc);obj.gemma31b_original_qat_tile_layer(*self.tensors())
            _,args=obj.kn_graph.calls[-1]
            self.assertEqual(args[1:],('gemma31b_original_qat_group32_v1',[1,64,128]))
            self.assertEqual(args[0].shape[:2],((1,1,1),(128,1,1)))
            self.assertTrue(obj._gemma31b_original_qat_tile)
    def test_raw_marlin_layout_wrong_precision_stride_and_alias_reject_before_graph(self):
        for index,field,value in [(1,'shape',(16,64)),(2,'dtype','fp32'),(1,'stride',(1,64)),(3,'base_guid',999)]:
            obj=self.method();tensors=self.tensors();setattr(tensors[index],field,value)
            if field=='base_guid':tensors[0].base_guid=999
            with self.assertRaises(ValueError):obj.gemma31b_original_qat_tile_layer(*tensors)
            self.assertEqual(obj.kn_graph.calls,[])
    def test_two_tile_binder_preserves_actual_buffer_objects(self):
        calls=[]
        class Runtime:
            mode='onepass';_is_compiled=False;target_cc=89
            def attach_input(self,tensor,name):calls.append(('bind',tensor,name));return tensor
            def gemma31b_original_qat_tile_layer(self,*args):calls.append(('task',args))
        objects=[object() for _ in range(7)]
        outputs=bind(Runtime(),objects[0],[(objects[1],objects[2]),(objects[3],objects[4])],objects[5:])
        self.assertEqual(outputs,objects[5:]);self.assertEqual(len([c for c in calls if c[0]=='task']),2)
        self.assertIs(calls[4][1][0],objects[0])
    def test_native_repack_control_uses_original_qat_type_and_no_activation_conversion(self):
        calls=[]
        class NativeTensor:
            def __init__(self,shape,dtype):self.shape=shape;self.dtype=dtype;self.device='CPU_protocol_fixture'
            def t(self):calls.append(('transpose',self.shape));return self
            def contiguous(self):return self
        def record(name,value):
            def call(*args,**kwargs):calls.append((name,args,kwargs));return value
            return call
        ops=SimpleNamespace(gptq_marlin_repack=record('repack','repacked'))
        helpers=SimpleNamespace(marlin_permute_scales=record('scales','permuted'),marlin_make_workspace_new=record('workspace','workspace'),
            marlin_make_empty=record('empty','empty'),apply_gptq_marlin_linear=record('apply','CPU_protocol_only'))
        out=native_tile(NativeTensor((1,128),'torch.bfloat16'),NativeTensor((64,16),'torch.int32'),NativeTensor((64,4),'torch.bfloat16'),
            ops=ops,helpers=helpers,scalar_types=SimpleNamespace(uint4b8='original_uint4b8'))
        self.assertEqual(out,'CPU_protocol_only')
        kwargs=next(c[2] for c in calls if c[0]=='apply')
        self.assertEqual(kwargs['wtype'],'original_uint4b8');self.assertTrue(kwargs['use_fp32_reduce'])
        self.assertIsNone(kwargs['input_dtype']);self.assertIsNone(kwargs['input_global_scale'])
        self.assertEqual(next(c[2] for c in calls if c[0]=='repack'),dict(size_k=128,size_n=64,num_bits=4,is_a_8bit=False))
    def test_unchanged_numeric_gate_and_two_real_trace_events_required(self):
        self.assertTrue(errors([1.,2.],[1.,2.])['passed'])
        self.assertFalse(errors([1.,3.],[1.,2.])['passed'])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'trace.csv'
            def write(rows):
                with path.open('w') as stream:
                    w=csv.DictWriter(stream,fieldnames=['task_type_id','task_type_name','duration_ns']);w.writeheader();w.writerows(rows)
            row=dict(task_type_id=126,task_type_name='TASK_GEMMA31B_ORIGINAL_QAT_TILE',duration_ns=10)
            write([row,row]);self.assertEqual(trace_gate(path)['Task126_events'],2)
            write([row]);
            with self.assertRaises(ValueError):trace_gate(path)


if __name__=='__main__':unittest.main()
