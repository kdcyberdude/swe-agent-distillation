"""Native group2/cache worker retaining the allocator's inactive blocks."""
from contextlib import contextmanager
import inspect
import linecache
from types import FunctionType, SimpleNamespace

try:
    from . import large_sft_group2_fastgate_run as parent
except ImportError:
    import large_sft_group2_fastgate_run as parent


def retained_binding(indices):
    saved = parent.parent.parent.group2.storage.saved
    source = inspect.getsource(saved.binding)
    before = '        if next(i for i in SAVED if start <= i < start+4) != start+3:\n'
    assert source.count(before) == 1
    changed = source.replace(before, before.replace('if next', 'if False and next'), 1)
    filename = __file__ + ':retained_binding'
    linecache.cache[filename] = (len(changed), None, changed.splitlines(True), filename)
    namespace = {**vars(saved), 'SAVED': indices}
    exec(compile(changed, filename, 'exec'), namespace)
    return namespace['binding']


def saved_provider(indices):
    cached = parent.parent
    provider = cached.parent.group2.saved_provider(indices)
    original = retained_binding(indices)
    @contextmanager
    def binding(policy, weights, *, enabled=False):
        with cached.cache.binding(weights, enabled=enabled) as stats, original(policy, weights, enabled=enabled) as saved_stats:
            saved_stats.update(selection='exact_decoder_graphs',
                global_layers=sum(i % 6 == 5 for i in indices), decode_cache=stats)
            yield saved_stats
    provider.binding = binding
    return provider


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['retain_allocator_cache'] is True
    return plan


def make_run(*args):
    cached = parent.parent
    proxy = SimpleNamespace(**{**vars(cached), 'saved_provider': saved_provider})
    function = FunctionType(parent.make_run.__code__, {**vars(parent), 'parent': proxy}, 'make_run')
    return function(*args)


def rank_main(*args):
    function = FunctionType(parent.rank_main.__code__, {**vars(parent), 'make_run': make_run}, 'rank_main')
    return function(*args)


if __name__ == '__main__':
    group2 = parent.parent.parent
    main = FunctionType(group2.main.__code__, {**vars(group2), 'rank_main': rank_main,
        'validate_plan': validate_plan, '__file__': __file__}, 'main')
    main()
