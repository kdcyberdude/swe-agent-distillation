import pytest
from benchmarks.training_perf.large_sft_root_anchor_perf_readout import packet_totals


def test_packet_totals_require_every_document_phase_tail_and_finite_positive_span():
    rows=[dict(repetition=r,document=d,phase=p,start=s,CUDA_stream_span_seconds=.1)
        for r in (0,1) for d in range(6) for p in ('forward','backward') for s in range(0,32212,1024)]
    assert packet_totals(rows)[1]['total']==pytest.approx(38.4)
    with pytest.raises(AssertionError):packet_totals(rows[:-1])
    for seconds in (float('nan'),float('inf'),0.,-1.):
        wrong=[*rows];wrong[0]={**wrong[0],'CUDA_stream_span_seconds':seconds}
        with pytest.raises(AssertionError):packet_totals(wrong)
