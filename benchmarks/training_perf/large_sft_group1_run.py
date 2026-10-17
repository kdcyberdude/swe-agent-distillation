"""One-layer groups retain native MLP graphs instead of replaying their tiles.

All matrix calls retain their original 1024-row geometry. Extra CPU group
boundaries trade host memory for enough device space to keep MLP intermediates.
This is an opt-in capacity/performance experiment, not a qualified recipe.
"""
from contextlib import contextmanager
import inspect
import linecache
from types import FunctionType, MethodType, SimpleNamespace

try:
    from . import large_sft_group2_noflush_run as parent
except ImportError:
    import large_sft_group2_noflush_run as parent

group2 = parent.parent.parent.parent
helpers = group2.group2
base = group2.base


def specialize(function, replacements):
    source = inspect.getsource(function)
    for before, after, count in replacements:
        assert source.count(before) == count, (before,source.count(before))
        source = source.replace(before,after)
    filename = __file__+':'+function.__name__
    linecache.cache[filename] = (len(source),None,source.splitlines(True),filename)
    namespace = dict(function.__globals__)
    exec(compile(source,filename,'exec'),namespace)
    return namespace[function.__name__]


cursor = specialize(helpers.cursor, [
    ("'range(0, 60, 2)'", "'range(0, 60, 1)'",1),
    ("'start + 1'", "'start + 0'",1),
    ("'start + 2'", "'start + 1'",1),
    ("'len(self.layers) < 2'", "'len(self.layers) < 1'",1),
    ("'len(self.layers) == 2'", "'len(self.layers) == 1'",1),
    ("    return module_from(module,source,'cursor')\n",
     "    source=replace(source,'for slot, layer in enumerate(range(start, start + 1)):',\n"
     "                   'for slot, layer in ((start % 4, start),):',1)\n"
     "    return module_from(module,source,'cursor')\n",1)])
scheduler = specialize(helpers.scheduler, [
    ("'range(0, 60, 2)'", "'range(0, 60, 1)'",1),
    ("'s + 2'", "'s + 1'",1)])
grouped_forward = specialize(helpers.grouped_forward, [
    ("'range(start, start + 2)'", "'range(start, start + 1)'",1),
    ("'range(0, self.config.num_hidden_layers, 2)'", "'range(0, self.config.num_hidden_layers, 1)'",1)])
split = specialize(helpers.split, [
    ("'range(0, 60, 2)'", "'range(0, 60, 1)'",1),
    ("'layer // 2 * 2'", "'layer // 1 * 1'",1)])
configure_large = FunctionType(helpers.configure_large.__code__,
    {**vars(helpers),'split':split},'configure_large')


def group(self,start,phase):
    if self.inner is None:
        from contextlib import nullcontext
        return nullcontext()
    return self.inner.unit(f'large_native_layers_{start}_{start}',phase,
        0 if phase == 'replay' else self.inner.large_work[start][phase == 'backward'])


def saved_provider(indices):
    provider = parent.saved_provider(indices)
    provider.grouped_forward = grouped_forward
    return provider


@contextmanager
def mlp_binding(policy,torch,weights,*,enabled=False):
    assert enabled is True
    stats = dict(restored=False,cache_disabled=True,mlp_replay=False,
                 retained_original_1024_tile_graphs=True,arithmetic_changed=False)
    restores = []
    for layer in policy.text_model.layers:
        module = layer.mlp
        assert all(not p.requires_grad for p in module.parameters())
        original = module.forward
        def forward(_module, inputs):
            pieces = [_module._original_forward(_module,part) for part in inputs.split(1024,dim=-2)]
            return pieces[0] if len(pieces) == 1 else torch.cat(pieces,dim=-2)
        replacement = MethodType(forward,module)
        module.forward = replacement
        restores.append((module,original,replacement))
    try:
        yield stats
    finally:
        for module,original,replacement in reversed(restores):
            assert module.forward is replacement
            module.forward = original
        stats['restored'] = True


def render_factory(source,profile=False):
    source,seams = group2.render_factory(source,profile)
    return source,[(a,b.replace('runtime.weights.cursor.index == 60',
                               'runtime.weights.cursor.index == 120'),n) for a,b,n in seams]


def make_run(*args):
    fastgate = parent.parent.fastgate
    selected = SimpleNamespace(**{**vars(helpers),'saved_provider':saved_provider,
        'scheduler':scheduler,'cursor':lambda module:fastgate.bind(cursor(module))})
    storage = SimpleNamespace(**{**vars(group2.parent.storage),'mlp_binding':mlp_binding})
    activation = SimpleNamespace(**{**vars(group2.parent),'storage':storage})
    function = FunctionType(group2.make_run.__code__,{**vars(group2),'group2':selected,
        'parent':activation,'render_factory':render_factory},'make_run',group2.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    selected = SimpleNamespace(**{**vars(helpers),'configure_large':configure_large,'group':group})
    function = FunctionType(group2.rank_main.__code__,{**vars(group2),
        'make_run':make_run,'group2':selected},'rank_main')
    return function(plan,output)


def validate_plan(plan):
    parent.validate_plan({**plan,'group_size':2,
        'saved_decoders_per_group':{str(i):2 for i in range(6)}})
    assert plan['group_size'] == 1 and plan['mlp_replay'] is False
    assert plan['saved_decoders_per_group'] == {str(i):1 for i in range(6)}
    return plan


if __name__ == '__main__':
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
