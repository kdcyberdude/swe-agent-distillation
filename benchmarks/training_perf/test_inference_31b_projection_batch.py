"""CPU guards for the native 31B batch-geometry diagnostic."""
import pytest
import torch

import inference_31b_projection_batch as probe


def test_batch_comparison_separates_geometry_and_intra_batch_drift():
    base=torch.zeros(1,5376,dtype=torch.bfloat16)
    rows=base.repeat(6,1);rows[:,8]=1
    assert probe.compare(base,rows)==dict(first_row_mismatches=1,
        all_rows_mismatches_to_M1=6,intra_batch_mismatches=0,max_absolute_difference_to_M1=1.)
    rows[5,9]=2
    assert probe.compare(base,rows)['intra_batch_mismatches']==1


@pytest.mark.parametrize('bad', ['nonfinite','dtype'])
def test_rejects_invalid_outputs(bad):
    base=torch.zeros(1,5376,dtype=torch.bfloat16);actual=base.clone()
    if bad=='nonfinite':actual[0,0]=float('nan')
    else:actual=actual.float()
    with pytest.raises(ValueError):probe.compare(base,actual)


def test_original_signed_group32_reference_and_independent_scalar_checks():
    # Packed unsigned nibbles 0..15 represent signed values -8..7.
    nibble=torch.arange(8,dtype=torch.int64)
    word=sum(int(value)<<(4*index) for index,value in enumerate(nibble))
    packed=torch.full((5376,4),word,dtype=torch.int32)
    scales=torch.full((5376,1),.5,dtype=torch.bfloat16)
    x=torch.arange(32,dtype=torch.bfloat16)[None]
    reference,checks=probe.reference(x,packed,scales)
    expected=sum(float(i)*(float(i%8)-8)*.5 for i in range(32))
    assert reference.dtype==torch.float64 and torch.equal(reference,torch.full((1,5376),expected,dtype=torch.float64))
    assert all(row['absolute_error']<=row['bound'] for row in checks)


def test_only_declared_matrix_names():
    assert probe.prefix('35-o')=='model.language_model.layers.35.self_attn.o_proj'
    assert probe.prefix('15')=='model.language_model.layers.15.mlp.down_proj'
    with pytest.raises(ValueError):probe.prefix('16')


def test_gpu6_rejected_before_output_creation(tmp_path):
    with pytest.raises(ValueError):probe.launch(dict(gpu=6,gpu_uuid='excluded'),tmp_path/'never')
    assert not (tmp_path/'never').exists()
