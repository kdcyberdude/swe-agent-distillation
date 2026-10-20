"""Recover unqueued preparation after reboot; preserve the same one600 trial."""
import re
try:
    from . import large_sft50_prepare_cache33_sustained_seed7_v2 as parent
    from .. import large_sft_GPU6_backend_window as window
except ImportError:
    import large_sft50_prepare_cache33_sustained_seed7_v2 as parent
    window=parent.window


def source():
    original=parent.source();changed=original.replace('20261020-v2','20261020-v3')
    for before in set(re.findall(r'cache33_[A-Za-z0-9_]+_v2\.json',changed)):
        after=before.replace('_v2.json','_v3.json')
        assert before in changed;changed=changed.replace(before,after)
    return changed


if __name__=='__main__':exec(compile(source(),__file__+':same_bounded_trial_after_reboot','exec'),globals())
