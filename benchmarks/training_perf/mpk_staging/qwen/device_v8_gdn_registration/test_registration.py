import unittest
from pathlib import Path
from types import SimpleNamespace
from binding import control_values
from qwen_mtp_gdn_schema_v8 import validate_tensor_metadata
HERE=Path(__file__).parent
class Descriptor:
    def __init__(self,shape,dtype,i):self.shape=shape;self.stride=(shape[1],1);self.dtype=dtype;self.guid=i;self.base_guid=0
class TB:
    def __init__(self,*args):pass
    def new_input(self,*args):pass
class GDNTests(unittest.TestCase):
    def test_real_builder_sixinput_twooutput(self):
        ns=dict(bfloat16='BF16',float32='F32',int32='I32',TBGraph=lambda x:x,CyTBGraph=TB)
        exec('class M:\n'+(HERE/'python_method.inc').read_text(),ns)
        for dt,norm in [('BF16','BF16'),('F32','F32')]:
            calls=[];m=ns['M']();m.target_cc=89;m.kn_graph=SimpleNamespace(customized=lambda *a:None,register_task=lambda *a:calls.append(a))
            shapes=[(5,10240),(5,6240),(1,48),(1,48),(1,128),(1,8),(6,786432),(5,6144)]
            values=[Descriptor(s,t,i+1) for i,(s,t) in enumerate(zip(shapes,['BF16','BF16','F32',dt,norm,'I32','F32','BF16']))]
            m.qwen_original_gdn_mtp5_layer(*values);self.assertEqual(calls[0][2],[6,int(dt=='BF16'),int(norm=='BF16')])
            values[-1].base_guid=values[0].guid
            with self.assertRaises(ValueError):m.qwen_original_gdn_mtp5_layer(*values)
    def test_accepted_count_selects_native_source_and_duplicates_remain(self):
        p=dict(compact_state_slots=[1,2,1,3,4],native_accepted_count=3,compact_slot_count=5,compact_source_slot=1)
        self.assertEqual(control_values(p),[0,5,3,1,2,1,3,4])
        p['compact_source_slot']=2
        with self.assertRaises(ValueError):control_values(p)
    def test_actual_native_gate_out_rank3_not_previous_rank2(self):
        shapes=dict(mixed_qkv=[5,10240],a=[5,48],b=[5,48],output_gate=[5,48,128],native_output=[5,48,128],A_log=[48],before_state=[5,48,128,128],after_state=[5,48,128,128],dt_bias=[48],norm_weight=[128])
        m={n:dict(shape=s,dtype='torch.float32' if n in ('A_log','before_state','after_state') else 'torch.bfloat16') for n,s in shapes.items()}
        self.assertTrue(validate_tensor_metadata(m));m['output_gate']['shape']=[5,6144]
        with self.assertRaises(ValueError):validate_tensor_metadata(m)
    def test_actual_registration_scratch_and_full_head_loop(self):
        s=(HERE/'register_task.inc').read_text();p=(HERE/'task129.patch').read_text()
        self.assertIn('head<48',s);self.assertIn('mirage::runtime::MAX_DYNAMIC_SHARED_MEMORY_SIZE',s)
        self.assertIn('extern __shared__ __align__(16)',s);self.assertIn('std::make_tuple(6,2,TASK_QWEN_ORIGINAL_GDN_MTP5',p)
        self.assertIn('TASK_QWEN_ORIGINAL_GDN_MTP5 = 129',p)
if __name__=='__main__':unittest.main()
