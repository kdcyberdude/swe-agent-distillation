"""Independent current VJPs differing only in P/dS output store cache hints."""
from pathlib import Path

import small_sft_gradient_layout as parent


INSTANCES = []


def rewrite(source,*,policy='stream_outputs'):
    assert policy in ('stream_outputs','stream_outputs_KV_cg')
    edits=[(f'    tl.store({name}+offset,{value}.to(tl.bfloat16),live)',
            f'    tl.store({name}+offset,{value}.to(tl.bfloat16),live,cache_modifier=".cs")')
           for name,value in (('P','p'),('DS','ds'))]
    if policy=='stream_outputs_KV_cg':
        for name in ('k','v'):
            lines=[line for line in source.splitlines() if line.strip().startswith(name+'=tl.load('+name.upper()+'+')]
            assert len(lines)==1 and lines[0].endswith('other=0)')
            before=lines[0]
            edits.append((before,before[:-1]+',cache_modifier=".cg")'))
    changed=source
    for before,after in edits:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(edits):inverse=inverse.replace(after,before,1)
    assert inverse==source
    return changed


def build(torch,*,policy):
    assert policy in ('native','stream_outputs','stream_outputs_KV_cg')
    module=parent.load(Path(parent.__file__),'pack_cache_owned_provider')
    original=module.load
    def load(path,name):
        result=original(path,name)
        if policy!='native' and path.name=='small_sft_sparse_score.py':
            native=result.rewrite
            result.rewrite=lambda source:rewrite(native(source),policy=policy)
        return result
    module.load=load
    result=module.build(torch,column_output=False)
    assert result.proof['group_heads']==4
    result.proof['P_DS_store_cache_policy']=policy
    INSTANCES.append(result)
    return result
