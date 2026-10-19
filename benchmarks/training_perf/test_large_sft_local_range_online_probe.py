from types import SimpleNamespace
import weakref

import torch

from benchmarks.training_perf import large_sft_local_range_online_probe as probe


def test_all_32_packet_visits_close_and_release_output_before_next_visit():
    class Source:
        def __getitem__(self,key):return key[2].start,key[2].stop
    class Output:pass
    class Frame:
        def __init__(self):
            self.k=SimpleNamespace(_version=0);self.v=SimpleNamespace(_version=0);self.outputs=[]
        def forward(self,q,k,v,start):
            assert not self.outputs or self.outputs[-1]() is None
            assert q==k==v and q[0]==start
            self.forward_cursor.begin(*q);self.tags.publish(*q);self.tags.require(max(0,start-1024),q[1])
            self.k._version+=1;self.v._version+=1;self.versions=self.k._version,self.v._version
            self.forward_cursor.complete();value=Output();self.outputs.append(weakref.ref(value));return value
    frame=Frame();source=Source()
    for _ in range(2):
        assert probe.traverse(None,frame,source,source,source,32212)==32
        assert frame.forward_cursor.position==32212 and frame.forward_cursor.calls==32 and not frame.forward_cursor.failed
    assert len(frame.outputs)==64 and all(ref() is None for ref in frame.outputs)


def test_forward_FP64_reference_matches_full_causal_attention_for_every_head():
    generator=torch.Generator().manual_seed(73)
    q=torch.randn((1,32,13,256),generator=generator,dtype=torch.bfloat16)*.1
    k=torch.randn((1,16,13,256),generator=generator,dtype=torch.bfloat16)*.1
    v=torch.randn(k.shape,generator=generator,dtype=torch.bfloat16)
    positions,actual=probe.selected_Y(torch,q,k,v,13)
    mask=torch.ones((13,13),dtype=torch.bool).tril()
    expected=[]
    for head in range(32):
        logits=(q[0,head].double()@k[0,head//2].double().T).masked_fill(~mask,-torch.inf)
        expected.append((logits.softmax(-1)@v[0,head//2].double())[positions])
    torch.testing.assert_close(actual,torch.cat(expected),rtol=1e-12,atol=1e-12)
