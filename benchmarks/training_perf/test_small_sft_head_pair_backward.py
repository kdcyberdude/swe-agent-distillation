"""Native owner primals and Y/LSE packets, with changed replay Q/K/V in all pairs."""
import inspect
from pathlib import Path

import pytest
import torch

import small_sft_head_pair_backward as candidate
import small_sft_head_pair_backward_model as model
import small_sft_head_pair_cohort as cohort
import test_small_sft_head_pair_cohort as previous


source = cohort.replace(inspect.getsource(previous.test_three_passes_different_documents_keep_full_native_results), [
    ('    class Math:', '    reference = {}\n    class Math:', 1),
    ('def forward(self, q, k, v):return q+2*k+3*v, q.float().sum(-1).transpose(1,2).contiguous()',
     '''def forward(self, q, k, v):
            assert q.shape[2] == 8, 'No peer primal is allowed'
            result = q*k+v*v,q.float().sum(-1).transpose(1,2).contiguous()
            reference[q.shape[1]] = tuple(a.clone() for a in result)
            return result''', 1),
    ('def backward(self, g, *args):return g.clone(), g*2, g*3',
     '''def backward(self, g, q, k, v, y, lse):
            expected_y,expected_lse = reference[q.shape[1]]
            heads = slice(0,7) if q.shape[2] == 7 else slice(7,8) if q.shape[2] == 1 else slice(None)
            assert torch.equal(y,expected_y[:,:,heads]) and torch.equal(lse,expected_lse[:,heads])
            return g*k,g*q,(g*2)*v''', 1),
    ('gradients = pair.backward(incoming,q,k,v,y,lse)',
     'replayed = (q+.25*(step+1),k-.125*(step+1),v+.5*(step+1))\n            assert pair.context is None\n            gradients = pair.backward(incoming,*replayed,y,lse)', 1),
    ('torch.equal(y,q+2*k+3*v)', 'torch.equal(y,q*k+v*v)', 1),
    ('(incoming,incoming*2,incoming*3)', '(incoming*replayed[1],incoming*replayed[0],(incoming*2)*replayed[2])', 1),
    ('[(3,1,lengths[source],1,4),(1,lengths[source],1,4)]*3',
     '[(4,1,lengths[source],1,4),(1,lengths[source],1,4),(1,1,lengths[source])]*3', 1),
])
scope = vars(previous).copy()
exec(compile(source,__file__+':native-primal-changed-backward','exec'),scope)
check = scope['test_three_passes_different_documents_keep_full_native_results']


@pytest.mark.parametrize('receiver,source',cohort.PAIRS)
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float64])
def test_all_pairs_keep_native_primal_and_use_owner_Y_LSE(monkeypatch,receiver,source,dtype):
    monkeypatch.setattr(cohort,'HeadPair',candidate.HeadPair)
    check(monkeypatch,receiver,source,dtype)


def test_model_router_reuses_passed_SAC_lifecycle_and_worker_compiles():
    assert model.HeadPair is candidate.HeadPair
    assert model.FORWARD == 'small_sft::global_stream_forward' and model.BACKWARD == 'small_sft::global_bmm_backward'
    source = Path(candidate.__file__).with_name('small_sft_head_pair_backward_model_run.py').read_text()
    compile(source,'native-primal-model-worker','exec')
    base = Path(candidate.__file__).with_name('small_sft_head_pair_model_run.py').read_text()
    assert base.count('import small_sft_head_pair_model as peer_model') == 1
    assert 'closed_before_default_group_destroy' in Path(candidate.__file__).with_name('small_sft_head_pair_model.py').read_text()
