"""Private packing factory:128 query rows/8 warps, unchanged64 columns/K32."""
from pathlib import Path
from types import ModuleType

import small_sft_gradient_layout as parent


INSTANCES=[]


def geometry(source):
    edits=[('((rows+63)//64,(end+63)//64,group_heads)',
            '((rows+127)//128,(end+63)//64,group_heads)'),
           ('local_lse.stride(1),64,64,32,num_warps=4,num_stages=2',
            'local_lse.stride(1),128,64,32,num_warps=8,num_stages=2')]
    changed=source
    for before,after in edits:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(edits):inverse=inverse.replace(after,before,1)
    assert inverse==source
    return changed


def factory():
    source=Path(parent.__file__).read_text()
    before="                if arena is not None and filename.endswith(':score'):\n"
    after="                if filename.endswith(':score'):\n                    text = _pack_rows_geometry(text)\n"+before
    assert source.count(before)==1
    changed=source.replace(before,after,1)
    assert changed.replace(after,before,1)==source
    module=ModuleType('pack_rows_owned_factory')
    module.__dict__.update(__file__=parent.__file__,_pack_rows_geometry=geometry)
    exec(compile(changed,__file__+':factory','exec'),module.__dict__)
    return module


def build(torch,*,policy):
    assert policy in ('native','rows128')
    result=(parent if policy=='native' else factory()).build(torch,column_output=False)
    assert result.proof['group_heads']==4
    result.proof.update(packing_query_rows=64 if policy=='native' else 128,
        packing_warps=4 if policy=='native' else 8)
    INSTANCES.append(result)
    return result
