"""Annotation lifecycle, rank boundary and unchanged diagnostic recipe."""
import ast
import importlib.util
import linecache
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from benchmarks.training_perf import small_sft_operator_shapes as shapes

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_runtime():
    events = []
    state = dict(device=None,distributed=False)
    def set_device(rank):
        state['device'] = rank
        events.append(('device',rank))
    def initialize():
        state['distributed'] = True
        events.append('NCCL')
    def destroy():
        state['distributed'] = False
        events.append('destroy')
    class Context:
        def __enter__(self):
            events.append('enter')
        def __exit__(self,*exception):
            assert not state['distributed']
            events.append(('exit',exception[0]))
    def emit_nvtx(*,record_shapes):
        assert record_shapes and state['device']==2 and not state['distributed']
        events.append('emit')
        return Context()
    torch = SimpleNamespace(
        cuda=SimpleNamespace(set_device=set_device,is_initialized=lambda:state['device'] is not None,
                             current_device=lambda:state['device']),
        distributed=SimpleNamespace(is_initialized=lambda:state['distributed']),
        autograd=SimpleNamespace(profiler=SimpleNamespace(emit_nvtx=emit_nvtx)))
    dist = SimpleNamespace(init_process_group=initialize,destroy_process_group=destroy)
    return torch,dist,events,state


@pytest.mark.parametrize('fail',[False,True])
def test_private_main_start_boundary_and_exact_restoration(tmp_path,fail):
    torch,dist,events,state = fake_runtime()
    source = '''def main():
    rank = 2
    torch.cuda.set_device(rank)
    dist.init_process_group()
    try:
        if fail: raise ValueError('training failure')
        return 7 * 11
    finally:
        dist.destroy_process_group()
'''
    name = str(tmp_path/'native.py')
    linecache.cache[name] = (len(source),None,source.splitlines(True),name)
    module = ModuleType('private_native')
    module.__dict__.update(torch=torch,dist=dist,fail=fail)
    exec(compile(source,name,'exec'),module.__dict__)
    original = module.main
    observer = shapes.Observer(torch,rank=2,output=tmp_path)
    try:
        assert observer.install(module) is module
        if fail:
            with pytest.raises(ValueError,match='training failure'):module.main()
        else:assert module.main()==77
    finally:observer.close()
    assert events==[('device',2),'emit','enter','NCCL','destroy',('exit',None)]
    assert module.main is original and '_sft_shapes_observer' not in vars(module)
    assert not observer.installs and observer.context is None and not state['distributed']
    assert observer.state['started'] and observer.state['closed'] and observer.state['hooks_restored']


@pytest.mark.parametrize('device,distributed',[(None,False),(1,False),(2,True)])
def test_entry_guards_before_profiler(tmp_path,device,distributed):
    torch,dist,events,state = fake_runtime()
    state.update(device=device,distributed=distributed)
    observer = shapes.Observer(torch,rank=2,output=tmp_path)
    with pytest.raises(AssertionError):observer.start(torch,2)
    observer.close()
    assert events==[] and observer.state['CLI_only']


def test_worker_source_inverse_and_exact_native_loader_hook():
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = shapes.rewrite_worker(source)
    compile(changed,'shape_recipe','exec')
    edits = next(node.value for node in ast.walk(ast.parse(changed))
                 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='edits' for t in node.targets))
    edits = ast.literal_eval(edits)
    before,after = edits[0]
    bank = (HERE/'research/small_sft_util50_bank12_run.py').read_text()
    assert bank.count(before)==1
    native = bank.replace(before,after,1)
    compile(native,'bank_with_shapes','exec')
    assert native.replace(after,before,1)==bank
    assert after==before+"\n        if path.name == 'sft.py': module = _sft_shapes_observer.install(module)"
    assert '_configure_cache=configure, _sft_shapes_observer=_sft_shapes_observer))' in changed


def test_current_recipe_and_command_change_only_annotations(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    previous = load('small_sft_compressed_mlp_scratch_profile')
    current = load('small_sft_operator_shapes_profile')
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    assert current.rewrite(source)==shapes.rewrite_worker(previous.rewrite(source))
    compile(current.rewrite(source),'current_shape_recipe','exec')
    runner = load('small_sft_operator_shapes_nsys')
    old = load('small_sft_compressed_mlp_scratch_nsys')
    command = runner.command(Path('/repo'),Path('/extension'),Path('/out'))
    assert [a.replace('small_sft_operator_shapes_profile.py','small_sft_compressed_mlp_scratch_profile.py') for a in command]==old.command(Path('/repo'),Path('/extension'),Path('/out'))
    assert '--nproc-per-node=6' in command and not any(a.startswith('--pytorch') for a in command)
    assert command[command.index('--repeats')+1]=='1'
