import inspect
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_cached_tail as worker


def test_combined_seams_bind_with_exact_whole_source_inverse():
    base = worker.parent.base
    source, seams = worker.render_factory(inspect.getsource(base.make_rank_run), True)
    scope = {**vars(base), '_optimization_seams': seams, '_projection_reuse': worker.parent.reuse.binding,
        '_optimized_norm_storage': worker.parent.norms, '_write_optimization': worker.parent.write_optimization,
        '_qv_reuse': worker.qv.binding, '_tail_checkpoint': worker.tail.binding, '_write_extension': worker.write_extension,
        '_saved_tail_forward': worker.tail.grouped_forward}
    exec(compile(source, '<CPU_cached_tail>', 'exec'), scope)
    function = scope['make_rank_run']({}, SimpleNamespace(), object())
    assert function.sft600_source_inverse_verified
    private = inspect.getclosurevars(function).nonlocals['function']
    assert {'_qv_reuse', '_tail_checkpoint', '_write_extension'} <= set(private.__code__.co_names)
