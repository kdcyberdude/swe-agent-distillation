from pathlib import Path
from types import SimpleNamespace
import math,struct,unittest
from layout import active_indices,address,capacity,reduce_cpu
from event_dag import build,emit
HERE=Path(__file__).parent
class Descriptor:
    def __init__(self,shape,guid,base=0,offset=0):self.shape=shape;self.dtype='F32';self.stride=(shape[1],1);self.guid=guid;self.base_guid=base;self.view_offset=offset
class TB:
    def __init__(self,*args):pass
    def new_input(self,*args):pass
class NativeReductionTests(unittest.TestCase):
    def test_native_Ctmp_even_int4_groups_and_exact_addresses(self):
        for n in (64,128):
            expected={address(n,0,g,l,f) for g in (0,2,4,6) for l in range(n//2) for f in range(4)}
            self.assertEqual(expected,set(active_indices(n)));self.assertEqual(len(expected),capacity(n)//2)
            self.assertEqual(address(n,1,0,0,0),capacity(n))
    def test_source_order_cancellation_and_holes(self):
        n=128;size=capacity(n);rows=[]
        for value in (1.,-2.**25,2.**25):
            row=[None]*size
            for i in active_indices(n):row[i]=value
            rows.append(row)
        output=reduce_cpu(rows,n,[-999.]*size)
        self.assertTrue(all(output[i]==0 for i in active_indices(n)))
        active=set(active_indices(n));self.assertTrue(all(v==-999. for i,v in enumerate(output) if i not in active))
        other=reduce_cpu(list(reversed(rows)),n);self.assertTrue(all(other[i]==1 for i in active_indices(n)))
    def test_firstslice_copy_preserves_negativezero(self):
        n=64;row=[None]*capacity(n)
        for i in active_indices(n):row[i]=-0.
        out=reduce_cpu([row],n)
        self.assertTrue(all(math.copysign(1.,out[i])<0 for i in active_indices(n)))
    def test_concrete_event_DAG_rows_nativeorder_and_dependencies(self):
        graph=build(5376,21504,128);nodes={n['name']:n for n in graph['nodes']};reduce=nodes['ordered_reduce_tile0']
        producers=[nodes[n] for n in reduce['depends']]
        self.assertEqual([n['chunk']['K_begin'] for n in producers],[14336,7168,0])
        self.assertEqual([n['output_row'] for n in producers],[0,1,2]);self.assertEqual(reduce['slices'],3)
        self.assertEqual(nodes['native_epilogue_tile0']['depends'],['ordered_reduce_tile0'])
        self.assertEqual(len({n['name'] for n in graph['nodes']}),len(graph['nodes']))
        with self.assertRaises(NotImplementedError):emit(graph,SimpleNamespace())
    def test_actual_builder_guards_overlap_shape_and_alignment(self):
        ns=dict(float32='F32',TBGraph=lambda x:x,CyTBGraph=TB);exec('class Methods:\n'+(HERE/'python_method.inc').read_text(),ns)
        r=ns['Methods']();r.target_cc=120;calls=[];r.kn_graph=SimpleNamespace(customized=lambda *a:None,register_task=lambda *a:calls.append(a))
        a=Descriptor((3,2048),1,100,0);b=Descriptor((1,2048),2,100,3*2048*4)
        r.gemma31b_native_ordered_fp32_layer(a,b,128);self.assertEqual(calls[0][-1],[128,3,8])
        with self.assertRaisesRegex(ValueError,'overlap'):r.gemma31b_native_ordered_fp32_layer(a,Descriptor((1,2048),3,100,0),128)
        with self.assertRaisesRegex(ValueError,'alignment'):r.gemma31b_native_ordered_fp32_layer(a,Descriptor((1,2048),3,101,4),128)
    def test_actual_callback_preserves_FP32_and_padding(self):
        s=(HERE/'ordered_reduce.cuh').read_text()
        self.assertIn('__fadd_rn(partials[slice*capacity+index],value)',s);self.assertIn('if(group&1)continue;',s)
        self.assertNotIn('bfloat16',s);self.assertNotIn('__shared__',s)
        p=(HERE/'task132.patch').read_text();self.assertIn('TASK_GEMMA31B_NATIVE_ORDERED_FP32 = 132',p)
        self.assertIn('std::make_tuple(1,1,TASK_GEMMA31B_NATIVE_ORDERED_FP32',p)
if __name__=='__main__':unittest.main()
