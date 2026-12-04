from pathlib import Path
from types import SimpleNamespace

import pytest

import small_sft62_headsplit_attention as candidate
import small_sft62_headsplit_binding as binding
import small_sft62_headsplit_model as model
import small_sft62_headsplit_bracket as bracket


@pytest.mark.parametrize('capability', [8,12])
def test_architecture_primal_keeps_full_backward_and_canonical_storage(monkeypatch,capability):
    stream = SimpleNamespace(forward=lambda *a,**k:('selected','LSE'), SOURCE='native BF16/F32 kernel')
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda:(capability,0)))
    def primal(q,k,v):
        return stream.forward(torch,q,k,v,tile=64,columns=64,warps=8)
    backward,attention,vjp = object(),object(),object()
    result = SimpleNamespace(forward=primal,backward=backward,vjp=vjp,attention=attention,
        source='native full backward',proof={'VJP_source_sha256':'native','FROST_primal':{'enabled':capability==12}})
    launch = SimpleNamespace(metadata=SimpleNamespace(shared=65536),n_regs=190,n_spills=0,asm={'cubin':b'compiled'})
    monkeypatch.setattr(candidate.current,'build',lambda t,**kwargs:result)
    monkeypatch.setattr(candidate.candidate,'forward',lambda *a:('headsplit','LSE',launch))
    actual = candidate.build(torch,column_output=False,register=True)
    assert actual.backward is backward and actual.vjp is vjp and actual.attention is attention
    assert actual.source=='native full backward' and actual.proof['VJP_source_sha256']=='native'
    assert actual.forward(None,None,None)==('headsplit' if capability==8 else 'selected','LSE')
    assert actual.proof['headsplit_primal']['calls']==(1 if capability==8 else 0)
    assert actual.proof['FROST_primal']['enabled']==(capability==12)
    assert binding.create.__globals__['provider'] is candidate
    assert 'small_sft_compressed_mlp_scratch_binding' in binding.create.__code__.co_names


def test_complete_model_only_changes_primal_selection():
    text = Path(model.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    assert model.rewrite(text).replace("'../small_sft62_headsplit_binding.py'",
        "'../small_sft_compressed_mlp_scratch_binding.py'",1)==model.parent.rewrite(text)
    compile(model.source(),'headsplit_model','exec')
    compile(bracket.source(),'headsplit_bracket','exec')
