"""Six-rank storage ownership and exact selected worker/provider composition."""
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_compressible as storage
from benchmarks.training_perf import small_sft_gradient_layout as provider

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize('rank',range(6))
def test_arena_requires_explicit_current_owned_rank(monkeypatch,rank):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',','.join('GPU-'+str(i) for i in range(6)))
    monkeypatch.setenv('LOCAL_RANK',str(rank))
    calls = []
    tensor = SimpleNamespace(shape=(2,3),dtype=torch.float32,device=SimpleNamespace(index=rank))
    fake = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda:True,current_device=lambda:rank),
        bfloat16=torch.bfloat16,float32=torch.float32,from_dlpack=lambda capsule:tensor)
    extension = SimpleNamespace(allocate=lambda shape,bf16:calls.append((shape,bf16)))
    arena = storage.Arena(extension,rank=rank)
    assert arena.get(fake,'scratch',(2,3),torch.float32) is tensor
    assert arena.get(fake,'scratch',(2,3),torch.float32) is tensor
    assert calls == [([2,3],False)]
    with pytest.raises(ValueError,match='One initialized'):
        storage.Arena(extension).get(fake,'bad',(2,3),torch.float32)
    monkeypatch.setenv('LOCAL_RANK',str((rank+1)%6))
    with pytest.raises(ValueError,match='Explicit six-rank'):
        arena.get(fake,'bad',(2,3),torch.float32)
    arena.close()
    assert not arena.tensors


@pytest.mark.parametrize('arch', (8,12))
def test_registered_provider_preserves_measured_direct_factory(arch):
    seen = {}
    proxy = ModuleType('registration_test_torch');proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    proxy.library = SimpleNamespace(custom_op=lambda name,fn,**kw:seen.setdefault(name,(fn,kw))[0])
    arena = object()
    direct = provider.build(proxy,column_output=False,arena=arena)
    registered = provider.build(proxy,column_output=False,arena=arena,register=True)
    assert registered.source == direct.source
    assert set(seen)=={'small_sft::global_stream_forward','small_sft::global_bmm_backward'}
    assert seen['small_sft::global_bmm_backward'][0] is registered.backward
    assert registered.backward.__globals__['_vjp'] is registered.vjp
    assert registered.vjp.__globals__['_compressible_arena'] is arena
    assert callable(registered.attention)
    assert all(kw['mutates_args']==() for fn,kw in seen.values())
    assert not torch.cuda.is_initialized()


def test_private_loaded_provider_uses_outer_context_and_worker_inverse(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import small_sft_compressible_binding as owner
    import small_sft_compressible_run as worker
    spec = importlib.util.spec_from_file_location('private_compressed_provider',HERE/'small_sft_compressible_binding.py')
    private = importlib.util.module_from_spec(spec);spec.loader.exec_module(private)
    arena, state = object(),dict(provider=None)
    monkeypatch.setattr(owner,'_active',(arena,state))
    proof = dict(exact='measured allocation-only provider')
    fake = SimpleNamespace(attention=object(),proof=proof)
    calls = []
    monkeypatch.setattr(private.provider,'build',lambda *args,**kw:(calls.append(kw) or fake))
    assert private.create(None,enabled=True,tile=2) is fake.attention
    assert calls == [dict(column_output=False,arena=arena,register=True)]
    assert state['provider'] is proof
    with pytest.raises(RuntimeError,match='One private'):
        private.create(None,enabled=True,tile=2)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert "'../small_sft_selective_schedule.py'" in changed
    assert "'../small_sft_compressible_binding.py'" in changed
    assert 'with unbind.binding' in changed
    assert 'capacity, compressed.binding(torch, output=output, extension_path=_compressed_extension) as compressed_state, norm_rope.binding' in changed
    compile(changed,'compressed_recipe','exec')
