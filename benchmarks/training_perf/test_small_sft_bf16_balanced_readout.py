"""Balanced closure rejects corrupted masks, peer storage and numerical flags."""
from copy import deepcopy
from pathlib import Path
import pytest
from benchmarks.training_perf import small_sft_bf16_balanced_readout as readout


class Evidence:
    def __init__(self):
        count=35*4;size=12288*1536*2;tokens=readout.parent.base.TOKENS[0];pairs=512*513//2+(tokens-512)*512
        self.values={
          'rank0.mlp-replay.json':dict(peer=dict(rank=0,partner=2,source=False,rows=12288,forwards=count,backwards=count,bytes=0,
            saved=count,reused=count,max_bytes=2*2**30,peak_bytes=35*size,input_bank_count=35,input_bank_bytes=35*size,workspace_bytes=size,outbound_bytes=size)),
          'rank0.mask.json':dict(calls=4,tokens=tokens,nnz=pairs,bytes=4*(tokens+1)+5*pairs,max_bytes=128*2**20,
            logical_dense_bytes=tokens*tokens,layout='Exact boolean CSR causal512'),
          'rank0.ple-replay.json':dict(calls=4,context_evaluations=8,input_requires_grad=True)}
    def read(self,path):return self.values[path.name]


def test_balanced_actual_cache_contract():
    readout.validate_extra(Evidence(),Path('/unused'),0,3)


@pytest.mark.parametrize('file,field,value',[
 ('rank0.mask.json','nnz',1),('rank0.mask.json','calls',3),
 ('rank0.ple-replay.json','context_evaluations',4)])
def test_missing_mask_pairs_or_replay_rejected(file,field,value):
    evidence=Evidence();evidence.values[file][field]=value
    with pytest.raises(ValueError):readout.validate_extra(evidence,Path('/unused'),0,3)


def test_peer_bank_excess_storage_rejected():
    evidence=Evidence();evidence.values['rank0.mlp-replay.json']['peer']['input_bank_bytes']+=1
    with pytest.raises(ValueError):readout.validate_extra(evidence,Path('/unused'),0,3)


def test_passed_flag_cannot_hide_numerical_outlier():
    metric=dict(finite=True,passed=True,relative_L2=.003,max_error_over_reference_peak=.01)
    readout.checked_metrics(dict(Y=metric,dX=metric))
    broken=deepcopy(metric);broken['relative_L2']=.021
    with pytest.raises(ValueError):readout.checked_metrics(dict(dX=broken))


def test_all_bf16_metrics_are_identical_without_fp16_peak_adjustment():
    bound=dict(MFU_lower_pct=51.1,MFU_upper_pct=51.2)
    value=readout.all_bf16_efficiency(dict(whole=dict(full_six_hardware=bound),windows=[dict(full_six_hardware=bound)]*10))
    assert value['whole_lower_pct']==51.1 and value['minute_lower_pct']==[51.1]*10 and value['useful_FP16_fraction']==0
