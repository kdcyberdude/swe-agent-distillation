"""Private installation, verifier provenance and unchanged worker contracts."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import small_sft_compressed_mlp_scratch_cache as cache
import small_sft_compressed_mlp_scratch_binding as owner
import small_sft_compressed_mlp_scratch_model_run as worker
import small_sft_compressible_binding as original_owner


def test_private_cache_and_current_chunk_policy_are_preserved():
    original = cache.current.build()
    private = cache.build()
    assert private is not original and private._configure_math is cache.configure_math
    assert original._configure_math is cache.current.current.configure_math
    assert private.schedule_state==original.schedule_state
    assert cache.binding.__wrapped__.__code__ is cache.current.binding.__wrapped__.__code__


def test_wide_verifier_uses_original_native_math_and_shared_owner(monkeypatch):
    native = lambda *args:'native'
    module = SimpleNamespace(input_vjp=native,product=object(),gate=object())
    calls = [];state = dict(MLP_calls=0,MLP_rows=0,MLP_capacity=0);arena = object()
    monkeypatch.setattr(owner,'_active',(arena,state))
    def verify(mlp,x,dy,actual,original):
        assert original.input_vjp is native and actual=='compressed'
        assert mlp.gate_proj.weight is wg
        calls.append(original)
    def execute(t,original,x,incoming,weights,**kwargs):
        assert original.input_vjp is native and kwargs==dict(arena=arena,capacity=8192)
        return 'compressed'
    monkeypatch.setattr(cache.scratch,'input_vjp',execute)
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda:(8,9)))
    configured = cache.configure_math(module,torch,SimpleNamespace(verifier=verify))
    x = SimpleNamespace(shape=(1,123,1536));wg = SimpleNamespace(shape=(12288,1536))
    assert configured.input_vjp(torch,x,x,wg,object(),object())=='compressed'
    assert state==dict(MLP_calls=1,MLP_rows=123,MLP_capacity=8192) and len(calls)==1
    assert configured.input_vjp(torch,x,x,SimpleNamespace(shape=(6144,1536)),None,None)=='native'


def test_owner_and_worker_keep_original_caps_and_selected_model():
    assert original_owner._active is None
    assert owner.create is not original_owner.create and owner.binding is not original_owner.binding
    assert "clean['verified_compressed_allocations']==8" in owner.changed
    assert '(30 if rank in (0,1,5) else 23)*2**30' in owner.changed
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert "'../small_sft_compressed_mlp_scratch_cache.py'" in changed
    assert "'../small_sft_compressed_mlp_scratch_binding.py'" in changed
    assert 'with unbind.binding' in changed
    compile(changed,'compressed_MLP_recipe','exec')


def test_private_attention_provider_uses_same_mlp_storage_owner(monkeypatch):
    spec = importlib.util.spec_from_file_location('private_MLP_storage_provider',Path(owner.__file__))
    private = importlib.util.module_from_spec(spec);spec.loader.exec_module(private)
    arena = object();state = dict(provider=None)
    monkeypatch.setattr(owner,'_active',(arena,state))
    seen = [];proof = dict(qualified='original attention arithmetic')
    result = SimpleNamespace(proof=proof,attention=object())
    monkeypatch.setattr(private.provider,'build',lambda *args,**kwargs:(seen.append(kwargs) or result))
    assert private.create(None,enabled=True,tile=2) is result.attention
    assert seen==[dict(column_output=False,arena=arena,register=True)] and state['provider'] is proof
    assert original_owner._active is None
