import pytest
from benchmarks.training_perf.large_sft_lossless_slice import validate,source
from benchmarks.training_perf.large_sft_lossless_slice_probe import validate_plan


def test_rejects_misaligned_or_out_of_bounds_field_and_malformed_escape_map():
    metadata=dict(values=1024,header=1536+64,escaped_blocks=1)
    validate(metadata,1632,896,128)
    for offset,count in ((1,128),(0,0),(1024,128),(896,256),(-128,128),(0,129)):
        with pytest.raises(AssertionError):validate(metadata,1632,offset,count)
    for change in (dict(header=1536),dict(escaped_blocks=9),dict(values=1023)):
        with pytest.raises(AssertionError):validate({**metadata,**change},1632,0,128)
    with pytest.raises(AssertionError):validate(metadata,1633,0,128)
    assert 'def unpack_slice' in source()


def test_slice_probe_resource_contract():
    plan=dict(physical_gpus=[0,3],GPU_UUIDs=list(range(6)),tokens=[397,1024],
        patterns=['no_escape','half_escape','all_escape'],worker_seconds=180,updates=0,host_GiB=8,GPU_GiB=2)
    assert validate_plan(plan) is plan
    for key,value in (('physical_gpus',[6]),('tokens',[32768]),('updates',1),('GPU_GiB',3)):
        with pytest.raises(AssertionError):validate_plan({**plan,key:value})
