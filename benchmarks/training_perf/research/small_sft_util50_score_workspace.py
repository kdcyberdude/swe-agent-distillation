"""One bounded BF16 score workspace per global VJP, with unchanged packing and GEMMs."""
import importlib.util,inspect,linecache,textwrap
from pathlib import Path
HERE=Path(__file__).resolve().parent


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def create(torch,*,enabled=False,tile=None):
    base=load(HERE/'small_sft_util50_score_tiles.py','workspace_tiles');original=base.load
    def selected(path,name):
        module=original(path,name)
        if path.name=='small_sft50_cached_scheduled_attention.py':
            old_load=module.load
            def selected_score(path,name):
                score=old_load(path,name)
                if path.name=='small_sft_score_attention.py':
                    source=textwrap.dedent(inspect.getsource(score.create))
                    before='        for head in range(0,8,group_heads):'
                    after='        scratch=torch.empty((2,group_heads,2048,length),device=query.device,dtype=torch.bfloat16)\n'+before
                    assert source.count(before)==1;source=source.replace(before,after)
                    before='                p=torch.empty((group_heads,rows,end),device=query.device,dtype=torch.bfloat16)\n                ds=torch.empty_like(p)'
                    after='                count=group_heads*rows*end\n                p=scratch[0].view(-1)[:count].view(group_heads,rows,end)\n                ds=scratch[1].view(-1)[:count].view(group_heads,rows,end)'
                    assert source.count(before)==1;source=source.replace(before,after)
                    key=__file__+':factory'
                    linecache.cache[key]=(len(source),None,source.splitlines(True),key)
                    scope=dict(vars(score));exec(compile(source,key,'exec'),scope);score.create=scope['create']
                return score
            module.load=selected_score
        return module
    base.load=selected
    return base.create(torch,enabled=enabled,tile=tile if tile is not None else (2 if torch.cuda.get_device_capability()[0]==8 else 4))
