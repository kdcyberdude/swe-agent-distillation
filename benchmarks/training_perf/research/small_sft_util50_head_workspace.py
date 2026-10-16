"""Batch more independent attention heads using the existing bounded BF16 scratch."""
import importlib.util
from pathlib import Path
from types import ModuleType
HERE=Path(__file__).resolve().parent


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def create(torch,*,enabled=False,tile=None,heads=None):
    assert heads in (1,2,4,8)
    base=load(HERE/'small_sft_util50_score_workspace.py','head_workspace_parent');original=base.load
    def selected(path,name):
        module=original(path,name)
        if path.name=='small_sft_util50_score_tiles.py':
            old_load=module.load
            def selected_schedule(path,name):
                if path.name!='small_sft50_cached_scheduled_attention.py':return old_load(path,name)
                source=path.read_text();before='groups=2 if torch.cuda.get_device_capability()[0]==8 else 1'
                assert source.count(before)==1
                changed=source.replace(before,f'groups={heads}',1)
                assert changed.replace(f'groups={heads}',before,1)==source
                scheduled=ModuleType(name);scheduled.__file__=str(path)
                exec(compile(changed,__file__+':heads','exec'),scheduled.__dict__)
                return scheduled
            module.load=selected_schedule
        return module
    base.load=selected
    return base.create(torch,enabled=enabled,tile=tile)
