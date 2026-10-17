from types import SimpleNamespace

from benchmarks.training_perf import large_sft_native_pack_fusion_attention as provider


def test_local_and_global_kernel_selection_uses_original_group_geometry(monkeypatch):
    calls = []
    native = SimpleNamespace(pack=lambda *args:calls.append(('global',args)) or 'global',
        warp_pack=lambda *args:calls.append(('local',args)) or 'local')
    monkeypatch.setattr(provider.warp,'bind',lambda *args:native)
    def fake_factory(code,namespace,name):
        def create(torch,enabled):
            backend = namespace['fused'].bind(torch,'upstream','license','unused')
            local = SimpleNamespace(shape=(2,1024,2047))
            assert backend.pack(local,1024,1024,False) == 'local'
            assert backend.pack(SimpleNamespace(shape=(8,256,16384)),16128,256,False) == 'global'
            return SimpleNamespace(candidate_arithmetic='current; native1024threadILP4 global mask/softmax/pack fusion, unchangedFP32tree/exp/division andallGEMMs; local/smallrow fallback unchanged')
        return create
    monkeypatch.setattr(provider,'FunctionType',fake_factory)
    core = provider.create(None,enabled=True)
    assert calls[0][1][1:] == (1024,1024,1,1024,False)
    assert calls[1][1][1:] == (16128,256,False)
    assert 'currentVJPs unchanged' in core.candidate_arithmetic


def test_unaligned_global_tail_and_short_semantic_rows_keep_native_fallback():
    assert provider.admitted(1024,1491)
    assert not provider.admitted(1024,13)
    assert provider.admitted(None,32212)
    assert not provider.admitted(None,32101)
