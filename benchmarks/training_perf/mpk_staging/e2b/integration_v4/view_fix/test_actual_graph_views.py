"""Actual native Cython/C++ graph views, no mock tensors and no CUDA calls.

Run after coordinator rebuilds the isolated stage with the minimal source patch.
No weights, inference, GPU objects or CUDA initialization.
"""
import argparse
import json
from pathlib import Path
import sys
import unittest

p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.stage/'python'))
import torch

def forbidden(*args,**kwargs):raise RuntimeError('CPU-only actual graph test attempted CUDA access')
for name in ('_lazy_init','init','is_available','device_count','current_device','get_device_capability','get_device_properties','set_device'):
    setattr(torch.cuda,name,forbidden)
import mirage
if not Path(mirage.__file__).resolve().is_relative_to(a.stage.resolve()):raise RuntimeError('wrong stage import')

class ActualViews(unittest.TestCase):
    def setUp(self):self.g=mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
    def t(self,shape,strides):return self.g.new_input(dims=shape,strides=strides,dtype=mirage.bfloat16)
    def test_same_rank_PLE_reshape(self):
        x=self.t((1,8960),(8960,1));y=self.g.view(x,(35,256))
        self.assertEqual(y.shape,(35,256));self.assertEqual(y.stride,(256,1))
        self.assertEqual(y.base_guid,x.guid);self.assertEqual(y.view_offset,0)
    def test_q_head_roundtrip(self):
        x=self.t((1,4096),(4096,1));q=self.g.view(x,(8,512));back=self.g.view(q,(1,4096))
        self.assertEqual(q.stride,(512,1));self.assertEqual(back.stride,(4096,1))
        self.assertEqual(back.base_guid,x.guid);self.assertEqual(back.view_offset,0)
    def test_same_shape_strided_identity(self):
        x=self.t((2,4),(4,1));n=self.g.narrow(x,1,1,2);same=self.g.view(n,(2,2))
        self.assertEqual(n.stride,(4,1));self.assertEqual(same.stride,(4,1))
        self.assertEqual(same.view_offset,2);self.assertEqual(same.base_guid,x.guid)
    def test_noncontiguous_reshape_rejected(self):
        x=self.t((2,4),(4,1));n=self.g.narrow(x,1,1,2)
        with self.assertRaisesRegex(RuntimeError,'contiguous'):
            self.g.view(n,(1,4))
        with self.assertRaisesRegex(RuntimeError,'contiguous'):
            self.g.view(n,(4,))
    def test_contiguous_narrow_offset_preserved(self):
        x=self.t((4,4),(4,1));n=self.g.narrow(x,0,1,2);y=self.g.view(n,(1,8))
        self.assertEqual(y.stride,(8,1));self.assertEqual(y.view_offset,8)
        self.assertEqual(y.base_guid,x.guid)
    def test_singleton_axis_stride_permitted(self):
        x=self.t((1,8),(999,1));y=self.g.view(x,(2,4))
        self.assertEqual(y.stride,(4,1));self.assertEqual(y.base_guid,x.guid)

suite=unittest.defaultTestLoader.loadTestsFromTestCase(ActualViews)
result=unittest.TextTestRunner(verbosity=2).run(suite)
a.output.write_text(json.dumps({'actual_Cython_CPP_tests':result.testsRun,'success':result.wasSuccessful(),
    'scope':'CPU actual view metadata only; no inference/GPU'},indent=2)+'\n')
raise SystemExit(0 if result.wasSuccessful() else 1)
