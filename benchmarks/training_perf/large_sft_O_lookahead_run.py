"""Prefetch the next O with its root, retaining original codec and copy stream."""
from contextlib import contextmanager
import inspect
from types import FunctionType

try:
    from . import large_sft_native_gelu_product_run as parent
except ImportError:
    import large_sft_native_gelu_product_run as parent

base=parent.base
upstream=parent.parent.upstream


def root_source():
    original=inspect.getsource(upstream.pipeline.root_layers)
    before='''            elif weights.cursor.stage == 'recompute' and _index > 0:
                manager.prefetch(_index-1)
'''
    after='''            elif weights.cursor.stage == 'recompute':
                cache = _cache_module.ACTIVE
                assert cache.manager is manager and cache.weights is weights
                if _index == 59:cache.prefetch_O(_index)
                else:assert _index in cache.pending_O, 'O must be prepared one layer ahead'
                if _index > 0:
                    manager.prefetch(_index-1)
                    cache.prefetch_O(_index-1)
'''
    assert original.count(before)==1
    changed=original.replace(before,after)
    assert changed.replace(after,before)==original, 'Only O-copy launch placement changes'
    return changed


@contextmanager
def scoped():
    module=upstream.cache
    original_class,original_layers=module.Cache,module._root_layers
    class Cache(original_class):
        def __init__(self,*args):
            super().__init__(*args)
            self.stats.update(O_prefetches=0,O_prepared_consumers=0,maximum_pending_O=0)

        def prefetch_O(self,layer):
            assert layer not in self.pending_O
            super().prepare(layer)
            self.stats['O_prefetches']+=1
            self.stats['maximum_pending_O']=max(self.stats['maximum_pending_O'],len(self.pending_O))
            assert len(self.pending_O)<=2, 'Only current and next decoded O may be pending'

        def prepare(self,layer):
            # Existing attention-entry callback now verifies the earlier copy.
            assert layer in self.pending_O, 'Missing lookahead O before attention entry'
            self.stats['O_prepared_consumers']+=1

        def finish(self):
            assert self.stats['O_prefetches']==self.stats['O_prepared_consumers']==60
            assert self.stats['maximum_pending_O']==2
            super().finish()
    namespace={**vars(upstream.pipeline),'_cache_module':module}
    exec(compile(root_source(),__file__+':O_lookahead_inverse','exec'),namespace)
    replacement=namespace['root_layers']
    module.Cache,module._root_layers=Cache,replacement
    try:yield
    finally:
        assert module.Cache is Cache and module._root_layers is replacement
        module.Cache,module._root_layers=original_class,original_layers


def rank_main(plan,output):
    with scoped():return parent.rank_main(plan,output)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['prefetch_next_O_with_next_root'] is True
    assert plan['maximum_pending_decoded_O']==2
    return plan


if __name__=='__main__':
    group2=parent.paired.group1.group2
    main=FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
