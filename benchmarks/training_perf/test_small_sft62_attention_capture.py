"""Observer ownership, immutable numerical storage, and unchanged native results."""
import json
import hashlib
from types import SimpleNamespace

import pytest
import torch

from small_sft62_attention_capture import Capture
from small_sft62_attention_run import validate_extension


def inputs():
    torch.manual_seed(823)
    q = torch.randn(1, 17, 8, 256, dtype=torch.bfloat16)
    k = torch.randn(1, 17, 1, 256, dtype=torch.bfloat16).expand_as(q).contiguous()
    v = k*2
    return (q*.5, q, k, v, q*3, torch.randn(1,8,17), None, None, 17, 17, 0., True,
            torch.empty(0,dtype=torch.int64), torch.empty(0,dtype=torch.int64))


def test_pass_through_and_lossless_copy(tmp_path):
    args = inputs()
    result = tuple(x.clone() for x in args[1:4])
    calls = []
    def original(*args, **kwargs):
        calls.append((args,kwargs))
        return result
    options = dict(scale=1., window_size_left=511, window_size_right=0)
    probe = Capture(torch, rank=2, output=tmp_path)
    assert probe.call(original,*args,**options) is result
    assert probe.call(original,*args,**options) is result
    saved = probe.values['Q'].clone()
    args[1].zero_()
    assert torch.equal(probe.values['Q'],saved)
    assert torch.equal(probe.values['K'].expand_as(args[2]),args[2])
    probe.close()
    report = json.loads((tmp_path/'rank2.attention-capture.json').read_text())
    assert report['complete'] and report['native_calls'] == 2 and len(report['tensors']) == 11
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',[False,True])
def test_binding_restores_exact_owner(tmp_path,failure):
    original = object()
    fake = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(_flash_attention_backward=original)))
    probe = Capture(fake,rank=2,output=tmp_path)
    try:
        with probe.binding():
            assert fake.ops.aten._flash_attention_backward is not original
            if failure:
                raise RuntimeError('partial capture')
    except RuntimeError:
        assert failure
    assert fake.ops.aten._flash_attention_backward is original


def test_incorrect_window_fails_without_result_replacement(tmp_path):
    probe = Capture(torch,rank=2,output=tmp_path)
    with pytest.raises(ValueError,match='Original unpadded'):
        probe.call(lambda *args,**kwargs:args[1:4], *inputs(),
                   scale=1.,window_size_left=512,window_size_right=0)
    assert not probe.values


def test_extension_file_build_proof_before_cuda(tmp_path):
    with pytest.raises(ValueError,match='not its build directory'):
        validate_extension(tmp_path)
    library = tmp_path/'example.so'
    library.write_bytes(b'CPU-only test fixture, never imported')
    proof = dict(passed=True,extension=str(library),
                 extension_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
    (tmp_path/'result.json').write_text(json.dumps(proof))
    validate_extension(library)
    library.write_bytes(b'changed')
    with pytest.raises(ValueError,match='build/hash proof'):
        validate_extension(library)
    assert not torch.cuda.is_initialized()
