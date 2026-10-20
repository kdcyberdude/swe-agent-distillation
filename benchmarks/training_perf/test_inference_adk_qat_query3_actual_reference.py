"""Check actual-position FP64 against the existing full-prefix reference."""
import unittest


class ActualReferenceTests(unittest.TestCase):
    def test_native_none_mode_accepts_identity_scale_buffers_only(self):
        import torch
        from inference_adk_qat_query3_actual_audit import validate_metadata
        meta=dict(max_seqlen_q=3,causal=True,window_size=[-1,-1],softmax_scale=.125,softcap=0.,
                  kv_quant_mode=dict(name='NONE',value=0,enum_type='vllm.v1.kv_cache_interface.KVQuantMode'))
        tensors={name:torch.ones((120,1),dtype=torch.float32) for name in ('k_descale','v_descale')}
        validate_metadata(meta,tensors)
        with self.assertRaises(AssertionError):
            validate_metadata(dict(meta,kv_quant_mode=dict(name='FP8_PER_TENSOR',value=1,enum_type='KVQuantMode')),tensors)
        tensors['k_descale'].fill_(.5)
        with self.assertRaises(AssertionError):validate_metadata(meta,tensors)

    def test_same_represented_inputs_and_causal_positions(self):
        import torch
        from inference_adk_qat_attention_numeric import reference
        from inference_adk_qat_query3_actual_audit import reference_actual
        torch.set_num_threads(1)
        generator=torch.Generator().manual_seed(17)
        q=torch.randn((61,4096),generator=generator,dtype=torch.bfloat16)
        k=torch.randn((61,512),generator=generator,dtype=torch.bfloat16)
        v=torch.randn((61,512),generator=generator,dtype=torch.bfloat16)
        for rows in (torch.tensor([0]),torch.tensor([0,17]),torch.tensor([17,39,60])):
            for cap in (0.,1.):
                meta=dict(num_heads=8,num_kv_heads=1,head_size=512,scale=.125,
                          sliding_window=[-1,-1],logits_soft_cap=cap)
                expected=reference(q,k,v,rows,meta)
                actual=reference_actual(q[rows].reshape(-1,8,512),k.reshape(-1,1,512),
                    v.reshape(-1,1,512),rows,dict(causal=True,window_size=[-1,-1],softmax_scale=.125,softcap=cap))
                self.assertTrue(torch.allclose(actual,expected,rtol=1e-12,atol=1e-12))
        self.assertFalse(torch.cuda.is_initialized())

    def test_wrong_position_and_precision_are_rejected(self):
        import torch
        from inference_adk_qat_query3_actual_audit import reference_actual
        q=torch.ones((1,8,512),dtype=torch.bfloat16)
        k=torch.ones((2,1,512),dtype=torch.bfloat16)
        meta=dict(causal=True,window_size=[-1,-1],softmax_scale=.125,softcap=0.)
        for rows in (torch.tensor([-1]),torch.tensor([2])):
            with self.assertRaises(AssertionError):reference_actual(q,k,k,rows,meta)
        with self.assertRaises(AssertionError):reference_actual(q.float(),k,k,torch.tensor([1]),meta)


if __name__=='__main__':unittest.main()
