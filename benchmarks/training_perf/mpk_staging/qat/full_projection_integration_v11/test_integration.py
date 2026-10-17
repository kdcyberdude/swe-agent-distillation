"""Stdlib protocol/semantic checks, never actual MPK execution or GPU evidence."""
import copy,unittest
from pathlib import Path
from types import SimpleNamespace
from plan import prepare,lower
from device import generate,NATIVE
HERE=Path(__file__).parent
class Tensor:
    counter=1
    def __init__(self,shape,dtype,root=None,offset=0,stride=None):
        self.shape=tuple(shape);self.dtype=dtype;self.stride=tuple(stride or (shape[1],1));self.view_offset=offset;self.guid=Tensor.counter;Tensor.counter+=1;self.base_guid=root or 0
class TB:
    def __init__(self,*args):pass
    def new_input(self,*args):pass
ns=dict(bfloat16='BF16',int32='I32',float32='F32',TBGraph=lambda t:t,CyTBGraph=TB)
exec('class Methods:\n'+(HERE.parent/'full_projection_tasks_v9/python_method.inc').read_text()+(HERE/'methods.inc').read_text(),ns)
class Mpk(ns['Methods']):
    def __init__(self):
        self.target_cc=120;self._qat_symbolic_codegen_only=True;self.records=[];self.current=None
        self.kn_graph=SimpleNamespace(customized=self.customized,register_task=self.register)
    def customized(self,tensors,tb):self.current=tensors
    def register(self,tb,name,params):self.records.append(dict(name=name,tensors=self.current,params=params))
    def narrow(self,t,dim,start,length):
        shape=list(t.shape);shape[dim]=length;size=2 if t.dtype=='BF16' else 4
        return Tensor(shape,t.dtype,t.base_guid or t.guid,t.view_offset+start*t.stride[dim]*size,t.stride)
def tensors(p):
    n,k=p['N'],p['K'];rows,cap=p['partials']['shape'];tn=p['config']['thread_N']
    return [Tensor((1,k),'BF16'),Tensor((k//16,n*2),'I32'),Tensor((k//32,n),'BF16'),Tensor((1,n),'BF16'),Tensor((rows,cap),'F32'),Tensor((n//tn,cap),'F32')]
class Integration(unittest.TestCase):
    def test_unobserved_and_selected256_reject(self):
        with self.assertRaises(ValueError):prepare(5376,21504,170,101376)
        with self.assertRaises(NotImplementedError):prepare(5376,21504,128,101376,symbolic=True)
    def test_wholeCTA_multirow_and_every_reducer_dependency(self):
        p=prepare(2048,5376,170,101376,symbolic=True);mpk=Mpk();result=lower(mpk,p,*tensors(p))
        ct=[r for r in mpk.records if r['name']=='gemma31b.native-CTA-partials/v1'];red=[r for r in mpk.records if r['name']=='gemma31b.native-marlin-ordered-fp32/v1']
        self.assertEqual(result['Task133'],len(p['tasks']));self.assertTrue(any(len(r['tensors'])==6 for r in ct))
        self.assertLess(len(ct),sum(len(t['chunks']) for t in p['tasks']))
        # Independent interval oracle verifies all rows read by each reducer
        # have exactly one distinct wholeCTA writer, with no duplicate writes.
        writers={}
        for i,r in enumerate(ct):
            for t in r['tensors'][4:]:
                key=(t.base_guid,t.view_offset);self.assertNotIn(key,writers);writers[key]=i
        for r in red:
            t=r['tensors'][0];covered=[]
            for row in range(t.shape[0]):covered.append(writers[(t.base_guid,t.view_offset+row*t.stride[0]*4)])
            self.assertEqual(len(covered),r['params'][1])
        self.assertEqual(len(red),32);self.assertEqual(result['Task134'],32)
    def test_plan_tampering_and_symbolic_runtime_guard(self):
        p=prepare(5376,21504,170,101376,symbolic=True);mpk=Mpk();bad=copy.deepcopy(p);bad['tasks'][0]['output_rows'][0]+=1
        with self.assertRaises(ValueError):lower(mpk,bad,*tensors(p))
        mpk._qat_symbolic_codegen_only=False
        with self.assertRaises(ValueError):lower(mpk,p,*tensors(p))
        self.assertEqual(mpk.records,[])
    def test_full_projection_workspace_alias_rejects_before_graph_mutation(self):
        p=prepare(2048,5376,170,101376,symbolic=True);args=tensors(p);args[5].base_guid=args[0].guid;mpk=Mpk()
        with self.assertRaises(ValueError):lower(mpk,p,*args)
        self.assertEqual(mpk.records,[])
    def test_actual_builder_shape_dispatch_count_overlap_guards(self):
        p=prepare(5376,21504,170,101376,symbolic=True);a,b,s,o,part,r=tensors(p);mpk=Mpk();task=p['tasks'][0];tn=p['config']['thread_N']
        params=[p['N'],p['K'],170,101376,task['virtual_CTA'],tn,p['config']['thread_K'],len(task['chunks'])];out=[mpk.narrow(part,0,row,1) for row in task['output_rows']]
        mpk.gemma31b_native_CTA_layer(a,b,s,o,out,params)
        bad=copy.copy(b);bad.dtype='BF16'
        with self.assertRaises(ValueError):mpk.gemma31b_native_CTA_layer(a,bad,s,o,out,params)
        with self.assertRaises(ValueError):mpk.gemma31b_native_CTA_layer(a,b,s,o,out,params[:-1]+[3])
        bad=copy.copy(out[0]);bad.base_guid=a.guid;bad.view_offset=0
        with self.assertRaises(ValueError):mpk.gemma31b_native_CTA_layer(a,b,s,o,[bad]+out[1:],params)
    def test_epilogue_source_byte_identical_and_no_output_offset_array(self):
        a,b,e=generate();native=NATIVE.read_text();self.assertIn(e,native);self.assertIn(e,b)
        self.assertEqual(a,(HERE/'gemma31b_native_cta_rows_v11.cuh').read_text());self.assertEqual(b,(HERE/'gemma31b_native_epilogue_v11.cuh').read_text())
        self.assertIn('original_partial_rows[export_cursor]',a);self.assertNotIn('tile_row_offsets',a)
        self.assertIn('write_result(true);',b)
if __name__=='__main__':unittest.main()
