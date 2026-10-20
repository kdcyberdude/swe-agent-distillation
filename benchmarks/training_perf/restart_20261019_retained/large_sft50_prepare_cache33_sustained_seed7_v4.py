"""Same unstarted600 trial, with both source-transform bindings explicit."""
import re
try:
    from . import large_sft50_prepare_cache33_sustained_seed7_v3 as recovery
except ImportError:
    import large_sft50_prepare_cache33_sustained_seed7_v3 as recovery
window=recovery.window
legacy=recovery.parent.legacy


def source():
    changed=recovery.source().replace('20261020-v3','20261020-v4')
    for before in set(re.findall(r'cache33_[A-Za-z0-9_]+_v3\.json',changed)):
        changed=changed.replace(before,before.replace('_v3.json','_v4.json'))
    return changed


if __name__=='__main__':exec(compile(source(),__file__+':same_unstarted600_explicit_source_bindings','exec'),globals())
