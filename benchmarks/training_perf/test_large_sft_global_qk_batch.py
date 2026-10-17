import ast
import inspect

from benchmarks.training_perf import large_sft_global_qk_batch_forward as candidate
from benchmarks.training_perf import large_sft_global_qk_forward_probe as probe


def test_exact_native_inverse_keeps_softmax_PV_and_backward_source():
    upstream = candidate.parent
    spec = upstream.importlib.util.spec_from_file_location('native_QK_source_test',upstream.NATIVE)
    provider = upstream.importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
    source = provider.sources()[0]
    original = candidate.base.transform(source)
    changed = candidate.transform(source)
    ast.parse(changed)
    seam = '    def probability(q,k,start,end,kstart,head,phase,groups,dim,window):\n'
    assert changed.replace(candidate.AFTER,candidate.BEFORE).replace(candidate.INITIALIZE+seam,seam) == original
    assert changed[changed.index('    def vjp('):] == original[original.index('    def vjp('):]


def test_full_forward_probe_source_inverse_runs_before_any_GPU_access(monkeypatch):
    def compile_only(source,filename,mode):
        ast.parse(source)
        raise RuntimeError('validated full probe source')
    monkeypatch.setattr(probe,'compile',compile_only,raising=False)
    import pytest
    with pytest.raises(RuntimeError,match='validated full probe source'):probe.run({},None)


def test_statistics_export_clone_has_all_required_native_factory_globals():
    from types import FunctionType,SimpleNamespace
    clone = FunctionType(candidate.create.__code__,{**vars(candidate),'fused':SimpleNamespace()},'create')
    required = set(inspect.getclosurevars(clone).unbound)
    assert not {'parent','current','transform','ARTIFACTS','FunctionType','ModuleType','fused'} & required
    assert set(inspect.getclosurevars(candidate.base.create).globals) <= set(inspect.getclosurevars(clone).globals)
