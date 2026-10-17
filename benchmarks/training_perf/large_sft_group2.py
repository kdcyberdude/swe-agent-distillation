"""Private two-layer checkpoint schedule with unchanged raw shards and arithmetic."""
from contextlib import contextmanager, nullcontext
import inspect
import linecache
from types import ModuleType, SimpleNamespace

try:
    from . import large_sft_activation_storage as storage
except ImportError:
    import large_sft_activation_storage as storage


def replace(source,before,after,count):
    assert source.count(before)==count,(before,source.count(before),count)
    return source.replace(before,after)


def module_from(module, source, label):
    filename=__file__+':'+label
    linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
    fork=ModuleType(module.__name__+'_group2');fork.__dict__.update(vars(module))
    exec(compile(source,filename,'exec'),fork.__dict__)
    return fork


def cursor(module):
    source=inspect.getsource(module)
    for before,after,count in (('range(0, 60, 4)','range(0, 60, 2)',3),
        ('start + 4','start + 2',3),('start + 3','start + 1',1),
        ('len(self.layers) < 4','len(self.layers) < 2',1),
        ('len(self.layers) == 4','len(self.layers) == 2',2)):
        source=replace(source,before,after,count)
    return module_from(module,source,'cursor')


def scheduler(module):
    source=inspect.getsource(module)
    source=replace(source,'range(0, 60, 4)','range(0, 60, 2)',1)
    source=replace(source,'s + 4','s + 2',1)
    return storage.offload_scheduler(module_from(module,source,'scheduler'))


def grouped_forward(function):
    source=inspect.getsource(function)
    source=replace(source,'range(start, start + 4)','range(start, start + 2)',1)
    source=replace(source,'range(0, self.config.num_hidden_layers, 4)',
                          'range(0, self.config.num_hidden_layers, 2)',1)
    filename=__file__+':grouped_forward'
    linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
    namespace=dict(function.__globals__)
    exec(compile(source,filename,'exec'),namespace)
    return storage.saved_provider(tuple(range(60))).grouped_forward(namespace[function.__name__])


def saved_provider(indices):
    assert indices==tuple(range(60))
    original=storage.saved_provider(indices)
    return SimpleNamespace(binding=original.binding,grouped_forward=grouped_forward)


@contextmanager
def head_binding(policy,torch,ids,*,rank):
    stats=dict(offloaded=False,restored=False,head_transfers=0)
    try:yield dict(inputs=dict(input_ids=ids.unsqueeze(0)),stats=stats)
    finally:stats['restored']=True


def split(function):
    source=inspect.getsource(function)
    source=replace(source,'range(0, 60, 4)','range(0, 60, 2)',1)
    source=replace(source,'layer // 4 * 4','layer // 2 * 2',6)
    namespace=dict(function.__globals__)
    exec(compile(source,__file__+':useful_split','exec'),namespace)
    return namespace[function.__name__]


def configure_large(self,policy,owner,tokens,targets,original_report):
    retained=__import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    work,head=split(retained.observer.large_split)(policy,owner,tokens,targets)
    assert sum(sum(row) for row in work.values())+2*head==original_report['useful_model_training_flops_estimate']
    self.prepared_work=work


def group(self,start,phase):
    if self.inner is None:return nullcontext()
    assert start in self.inner.large_work
    return self.inner.unit(f'large_native_layers_{start}_{start+1}',phase,
        0 if phase=='replay' else self.inner.large_work[start][phase=='backward'])
