import sys
from pathlib import Path
from types import ModuleType
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
import genuine_attention_saved_tile_cuda_v1 as candidate


class SavedAttentionChecks(unittest.TestCase):
    def test_paged_cache_CPU_exact_values_padding_masks_both_launch_forms(self):
        stub=ModuleType('vllm.v1.attention.ops.triton_unified_attention')
        calls=[]
        q=torch.arange(32*8,dtype=torch.float32).reshape(1,32,1,8).to(torch.bfloat16)
        k=torch.randn(1,4,37,8,dtype=torch.bfloat16)
        v=torch.randn_like(k)
        def backend(query,key,value,output,cu,qmax,lengths,kmax,scale,causal,window,table,softcap,*descales,**kwargs):
            self.assertEqual(query.shape,(1,32,8))
            self.assertTrue(torch.equal(query,q[:,:,0]))
            self.assertEqual(key.shape,(3,16,4,8))
            for actual,original in [(key,k),(value,v)]:
                flat=actual.reshape(48,4,8)
                self.assertTrue(torch.equal(flat[:37],original.transpose(1,2)[0]))
                self.assertEqual(torch.count_nonzero(flat[37:]).item(),0)
            self.assertEqual(cu.tolist(),[0,1]);self.assertEqual(lengths.tolist(),[37])
            self.assertEqual((qmax,kmax,scale,causal,softcap),(1,37,1.,True,0.))
            self.assertEqual(table.tolist(),[[0,1,2]])
            if kwargs:
                self.assertEqual(kwargs['num_par_softmax_segments'],16)
                self.assertEqual(kwargs['seq_threshold_3D'],1)
                self.assertEqual(kwargs['softmax_segm_output'].shape,(1,32,16,8))
            calls.append((window,bool(kwargs)));output.copy_(query)
        stub.unified_attention=backend
        with patch.dict(sys.modules,{stub.__name__:stub}):
            for window in (1024,None):
                for split in (False,True):
                    self.assertTrue(torch.equal(candidate.actor_paged(q,k,v,window,split),q))
        self.assertEqual(calls,[((1023,0),False),((1023,0),True),((-1,-1),False),((-1,-1),True)])
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_stride_reconstruction_and_exact_past_endpoints(self):
        physical=torch.randn(1,37,32,8,dtype=torch.bfloat16)
        view=physical.transpose(1,2)[:,:,10:26]
        original=torch.empty_strided
        def CPU_allocation(shape,stride,*,device,dtype):
            self.assertEqual(device,'cuda')
            return original(shape,stride,dtype=dtype,device='cpu')
        with patch.object(torch,'empty_strided',CPU_allocation):
            rebuilt=candidate.gpu_tensors({'tensors':{'query':view.detach().to('cpu',copy=True)},
                                           'original_strides':{'query':list(view.stride())}})['query']
        self.assertTrue(torch.equal(view,rebuilt));self.assertEqual(view.stride(),rebuilt.stride())
        self.assertNotEqual(view.data_ptr(),rebuilt.data_ptr())
        self.assertEqual(candidate.past_bounds({'query_position':13922,'window':1024}),(12899,13923))
        self.assertEqual(candidate.past_bounds({'query_position':13922,'window':None}),(0,13923))
        with self.assertRaises(ValueError):
            candidate.validate_records({'records':[{'layer_idx':5}],'arm':candidate.ARMS[0]})
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':
    unittest.main()
