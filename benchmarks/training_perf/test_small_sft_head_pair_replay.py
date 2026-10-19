"""Changed backward inputs must reach the remote VJP in every fixed pair."""
import inspect

import pytest
import torch

import small_sft_head_pair_cohort as cohort
import small_sft_head_pair_replay as candidate
import small_sft_head_pair_replay_probe as probe
import test_small_sft_head_pair_cohort as previous


source = inspect.getsource(previous.test_three_passes_different_documents_keep_full_native_results)
source = cohort.replace(source, [
    ('return q+2*k+3*v, q.float().sum(-1).transpose(1,2).contiguous()',
     'return q*k+v*v, q.float().sum(-1).transpose(1,2).contiguous()', 1),
    ('def backward(self, g, *args):return g.clone(), g*2, g*3',
     'def backward(self, g, q, k, v, *args):return g*k, g*q, (g*2)*v', 1),
    ('gradients = pair.backward(incoming,q,k,v,y,lse)',
     'replayed = (q+.25*(step+1),k-.125*(step+1),v+.5*(step+1))\n            if not pair.source:assert len(pair.context) == 2\n            gradients = pair.backward(incoming,*replayed,y,lse)', 1),
    ('torch.equal(y,q+2*k+3*v)', 'torch.equal(y,q*k+v*v)', 1),
    ('(incoming,incoming*2,incoming*3)', '(incoming*replayed[1],incoming*replayed[0],(incoming*2)*replayed[2])', 1),
    ('[(3,1,lengths[source],1,4),(1,lengths[source],1,4)]*3',
     '[(3,1,lengths[source],1,4),(4,1,lengths[source],1,4)]*3', 1),
])
scope = vars(previous).copy()
exec(compile(source, __file__+':changed-replay-inputs', 'exec'), scope)
check = scope['test_three_passes_different_documents_keep_full_native_results']


@pytest.mark.parametrize('receiver,source', cohort.PAIRS)
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float64])
def test_all_pairs_use_changed_replay_QKV_and_release_forward_inputs(monkeypatch, receiver, source, dtype):
    monkeypatch.setattr(cohort, 'HeadPair', candidate.HeadPair)
    check(monkeypatch, receiver, source, dtype)


def test_packet_capacity_original_source_and_probe_composition():
    assert 4*32768*512*2 == 128*2**20
    assert 'local=self.partial.backward(g[:,:,:7]' in candidate.source
    assert 'for a,b in zip(local,remote.unbind(0))' in candidate.source
    source = probe.rewrite(inspect.getsource(probe.parent.parent.host.parent.main))
    compile(source, 'actual-replay-cohort-probe', 'exec')
    assert 'Current backward Q/K/V/G peer payload' in source and 'global_six_max_wall_seconds' in source
