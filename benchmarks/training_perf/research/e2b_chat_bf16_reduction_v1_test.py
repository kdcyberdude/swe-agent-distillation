"""Focused descriptor/lifetime gate, no model weights or CUDA initialization."""
import unittest

import torch
from e2b_chat_bf16_reduction_v1_flags import disabled_bf16_reduction

FLAGS=((torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),
    (torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction'),
    (torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction'))


class Flags(unittest.TestCase):
    def setUp(self):
        self.original=[getattr(o,k) for o,k in FLAGS]
        self.assertEqual(self.original,[False,True,True,True])
        self.assertEqual([getattr(torch.backends.cuda.matmul,'allow_'+dtype+'_reduced_precision_reduction_split_k')
            for dtype in ('fp16','bf16')],[True,True])

    def tearDown(self):
        self.assertEqual([getattr(o,k) for o,k in FLAGS],self.original)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertEqual([getattr(torch.backends.cuda.matmul,'allow_'+dtype+'_reduced_precision_reduction_split_k')
            for dtype in ('fp16','bf16')],[True,True])

    def test_actual_descriptor_is_the_only_change_then_restores(self):
        with disabled_bf16_reduction(FLAGS):
            self.assertEqual([getattr(o,k) for o,k in FLAGS],[False,True,True,False])
        self.assertEqual([getattr(o,k) for o,k in FLAGS],self.original)

    def test_exception_and_unrelated_mutation_restore(self):
        with self.assertRaisesRegex(RuntimeError,'scoring failure'):
            with disabled_bf16_reduction(FLAGS):raise RuntimeError('scoring failure')
        with self.assertRaisesRegex(ValueError,'Unrelated'):
            with disabled_bf16_reduction(FLAGS):torch.backends.cuda.matmul.allow_tf32=True


if __name__=='__main__':unittest.main()
