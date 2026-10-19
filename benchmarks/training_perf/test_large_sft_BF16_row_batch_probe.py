import torch

from benchmarks.training_perf import large_sft_BF16_row_batch_probe as probe


def test_larger_rows_keep_the_original_architecture_provider(monkeypatch):
    calls=[]
    def matmul(torch,incoming,weight,unused,*,tile):
        calls.append((incoming.shape[0],tile))
        return incoming@weight
    monkeypatch.setattr(probe.dispatch.mm,'matmul',matmul)
    spec=dict(stem='model.language_model.layers.59.self_attn.q_proj',layer=59)
    value=torch.ones((4096,3),dtype=torch.bfloat16);weight=torch.ones((3,2),dtype=torch.bfloat16)
    for card in (3,0):
        result=probe.operation(torch,spec,card)(value,weight)
        assert torch.equal(result,torch.full((4096,2),3,dtype=torch.bfloat16))
    assert calls==[(4096,(64,128,32))]


def test_grouped_geometry_preserves_each_original_packet_and_row_reference():
    incoming=torch.arange(468*3).reshape(468,3)
    original=probe.repeated(incoming,1024)
    for rows in (2048,4096):
        grouped=probe.repeated(original,rows)
        assert grouped.is_contiguous()
        assert all(torch.equal(part,original) for part in grouped.split(1024))
        weight=torch.arange(6).reshape(3,2)
        assert torch.equal(grouped@weight,probe.repeated(original@weight,rows))


def test_bounded_metric_checks_late_chunks_against_the_same_global_RMS():
    from benchmarks.training_perf import large_sft_rmsnorm_oracle as metrics
    reference=torch.ones((3,2),dtype=torch.float64)
    value=reference.to(torch.bfloat16).repeat(4,1)
    check=probe.geometry_metric(torch,metrics,value,reference)
    assert probe.gates.passed(check) and check['all_output_rows_checked']==12
    assert len(check['chunk_checks'])==4
    value[-1,-1]=100
    failed=probe.geometry_metric(torch,metrics,value,reference)
    assert not probe.gates.passed(failed) and failed['significant_outlier_count']==1
