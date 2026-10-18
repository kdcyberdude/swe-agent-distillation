"""Finish the active document's cache through the existing layer dispatcher.

Documents shallow-copies the first stage and swaps its layers through proxies.
Stage-local attributes still name the first context; the active layer values
are the authoritative owner. Preserve every cache/allocator/numerical guard.
"""
from contextlib import contextmanager

try:
    from . import large_sft_root_anchor_cache_v2 as parent
except ImportError:
    import large_sft_root_anchor_cache_v2 as parent


def finish(stage,original):
    result=original(stage)
    roots=stage.layers[0].values.root_plan
    assert all(layer.values.root_plan is roots for layer in stage.layers),'Mixed document root owners'
    result['root_anchor_cache']=roots.report()
    return result


@contextmanager
def binding(*,debug=True):
    stage=parent.parent.mixed.Stage;original=stage.finish
    with parent.binding(debug=debug) as proof:
        previous=stage.finish
        def active(self):return finish(self,original)
        stage.finish=active;proof['root_anchor_finish_dispatch']='active_layer_cache'
        try:yield proof
        finally:
            assert stage.finish is active;stage.finish=previous
