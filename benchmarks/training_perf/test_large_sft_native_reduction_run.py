from benchmarks.training_perf import large_sft_native_reduction_run as worker


def test_rank_factory_uses_new_norm_and_preserves_other_scopes(monkeypatch):
    helper = worker.parent.parent.parent
    seen = {}
    namespace = {}
    exec('def run(plan, output):\n    _test_seen.update(plan=plan,output=output,norms=parent.norms,qkv=qv,checkpoint=tail)\n',namespace)
    # The fresh function receives each seam through its own globals.
    monkeypatch.setattr(helper, '_test_seen', seen, raising=False)
    monkeypatch.setattr(helper, 'rank_main', namespace['run'])
    worker.rank_main({'test':True},'output')
    assert seen['norms'] is worker.norms
    assert seen['qkv'] is worker.parent.parent.qkv
    assert seen['checkpoint'] is worker.parent.saved
    assert seen['plan'] == {'test':True} and seen['output'] == 'output'
