"""CPU-only contracts before the bounded atomic-reduction operation test."""
import unittest
from unittest.mock import patch

import torch
from vllm.model_executor.layers.quantization.utils import marlin_utils

from inference_adk_qat_atomic_probe import MARLIN_UTILS_SHA,represented_rows
from inference_adk_qat_attention_probe import sha


class AtomicProbeContracts(unittest.TestCase):
    def test_pinned_native_dispatch_source(self):
        self.assertEqual(sha(marlin_utils.__file__),MARLIN_UTILS_SHA)

    def test_unchanged_native_geometry_and_architecture_gate(self):
        cases=[((12,0),'cuda',1536,6144,True,True),
               ((8,9),'cuda',1536,6144,True,False),
               ((12,0),'cuda',2048,6144,True,False),
               ((12,0),'cuda',1536,1024,True,False),
               ((12,0),'cpu',1536,6144,True,False),
               ((12,0),'cuda',1536,6144,False,False)]
        for capability,device,n,k,enabled,expected in cases:
            with self.subTest(capability=capability,device=device,n=n,k=k,enabled=enabled), \
                    patch.object(marlin_utils.envs,'VLLM_MARLIN_USE_ATOMIC_ADD',enabled), \
                    patch.object(torch.cuda,'get_device_capability',return_value=capability), \
                    patch.object(marlin_utils,'maybe_warn_marlin_atomic_add'), \
                    patch.object(marlin_utils,'maybe_warn_marlin_atomic_add_env'):
                for m in (128,256,8192):
                    self.assertEqual(marlin_utils.should_use_atomic_add_reduce(
                        m,n,k,torch.device(device),torch.bfloat16),expected)
        self.assertFalse(torch.cuda.is_initialized())

    def test_shape_control_duplicates_real_rows_and_reference_without_retokenizing(self):
        inputs=torch.arange(256*3,dtype=torch.float32).reshape(256,3).to(torch.bfloat16)
        indices=torch.tensor([0,63,127]);reference=inputs[indices].double()
        x,expected,rows=represented_rows(inputs,reference,indices,256)
        self.assertTrue(torch.equal(x[:128],inputs[:128]))
        self.assertTrue(torch.equal(x[128:],inputs[:128]))
        self.assertEqual(rows.tolist(),[0,63,127,128,191,255])
        self.assertTrue(torch.equal(x[rows].double(),expected))
        for count in (128,8192):
            _,ref,selected=represented_rows(inputs,reference,indices,count)
            self.assertIs(ref,reference);self.assertIs(selected,indices)
        with self.assertRaises(ValueError):represented_rows(inputs,reference,indices,512)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
