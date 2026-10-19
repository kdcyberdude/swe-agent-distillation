"""Original retained32K native/candidate/native cost screen for exact unit skip."""
import inspect

import small_sft_forward_resources_probe as parent


def rewrite(source):
    edits=[('import small_sft_forward_resources as candidate',
            'import small_sft_forward_unit_scale as candidate'),
        ("native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}",'native_cases = {}')]
    changed=source
    for before,after in edits:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(edits):inverse=inverse.replace(after,before,1)
    assert inverse==source
    return changed


if __name__=='__main__':
    scope={**vars(parent),'__doc__':__doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)),__file__+':probe','exec'),scope)
    scope['main']()
