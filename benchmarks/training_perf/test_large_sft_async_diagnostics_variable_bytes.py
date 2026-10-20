import hashlib
import pytest
import torch
from benchmarks.training_perf import large_sft_async_diagnostics as module


def test_snapshot_offsets_match_original_logical_bytes_for_220_variable_strided_parameters(monkeypatch):
    # CPU copy-layout regression only; CUDA event/stream ordering has its own
    # leased witness. Do not initialize CUDA to test byte offsets.
    parameters=[torch.arange(32*(2+2*(i%5)),dtype=torch.bfloat16).reshape(32,-1) for i in range(220)]
    parameters[0]=parameters[0].T
    def metadata(values,*_):
        return tuple((id(p),p.data_ptr(),tuple(p.shape),tuple(p.stride()),p.numel()*p.element_size()) for p in values)
    monkeypatch.setattr(module,'parameter_metadata',metadata)
    helper=object.__new__(module.Diagnostics);helper.torch=torch;helper.rank=4;helper.metadata=metadata(parameters)
    helper.parameter_bytes=sum(row[-1] for row in helper.metadata)
    buffer=torch.empty(helper.parameter_bytes,dtype=torch.uint8)
    helper.copy_parameters(buffer,parameters)
    expected=hashlib.sha256()
    for parameter in parameters:expected.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    assert module.byte_sha(buffer)==expected.hexdigest()
    changed=list(parameters);changed[-1]=changed[-1].clone()
    with pytest.raises(AssertionError):helper.copy_parameters(buffer,changed)
