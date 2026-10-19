"""Device-safe NVTX shape annotations on a private native training function."""
import hashlib
import inspect
import json
import linecache
from pathlib import Path
import sys


class Observer:
    def __init__(self,torch,*,rank,output):
        self.torch,self.rank,self.output = torch,rank,Path(output)
        self.context = None
        self.installs = []
        self.state = dict(rank=rank,started=False,closed=False,rewrites=[])

    def install(self,module):
        original = module.main
        source = inspect.getsource(original)
        before = '    torch.cuda.set_device(rank)\n'
        after = before+'    _sft_shapes_observer.start(torch,rank)\n'
        assert source.count(before)==1 and source.index(before)<source.index('dist.init_process_group(')
        changed = source.replace(before,after,1)
        assert changed.replace(after,before,1)==source
        assert '_sft_shapes_observer' not in module.__dict__
        module.__dict__['_sft_shapes_observer'] = self
        name = __file__+':native-main'
        linecache.cache[name] = (len(changed),None,changed.splitlines(True),name)
        exec(compile(changed,name,'exec'),module.__dict__)
        self.installs.append((module,original,module.main))
        self.state['rewrites'].append(dict(original_sha256=hashlib.sha256(source.encode()).hexdigest(),
            changed_sha256=hashlib.sha256(changed.encode()).hexdigest(),entry_after_device_before_NCCL=True))
        return module

    def start(self,torch,rank):
        assert torch is self.torch and rank==self.rank and not self.state['started']
        assert torch.cuda.is_initialized() and torch.cuda.current_device()==rank
        assert not torch.distributed.is_initialized()
        context = torch.autograd.profiler.emit_nvtx(record_shapes=True)
        context.__enter__()
        self.context = context
        self.state['started'] = True

    def close(self):
        try:
            if self.context is not None:self.context.__exit__(*sys.exc_info())
            self.state['closed'] = True
        finally:
            self.context = None
            for module,original,changed in reversed(self.installs):
                assert module.main is changed
                module.main = original
                del module.__dict__['_sft_shapes_observer']
            self.installs.clear()
            self.state.update(hooks_restored=True,CLI_only=not self.state['started'],
                scope='NVTX operator/input-shape annotations only. Profiler entry synchronizes after selecting the correct device and before NCCL; exit occurs after the worker. No update-internal fences, tensor views/copies, graph or arithmetic rewrites. Diagnostic timing only.')
            self.output.mkdir(parents=True,exist_ok=True)
            (self.output/f'rank{self.rank}.operator-shapes.json').write_text(json.dumps(self.state,indent=2)+'\n')


def rewrite_worker(source):
    load = '        module = original(HERE / providers[path.name], name) if path.name in providers else original(path, name)'
    addition = '        ('+repr(load)+','+repr(load+"\n        if path.name == 'sft.py': module = _sft_shapes_observer.install(module)")+'),\n'
    edits = [('    edits = [\n','    edits = [\n'+addition),
             ('_configure_cache=configure))','_configure_cache=configure, _sft_shapes_observer=_sft_shapes_observer))')]
    changed = source
    for before,after in edits:
        assert changed.count(before)==1,before
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
    assert inverse==source
    return changed
