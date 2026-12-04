import ast
import inspect
import linecache
from pathlib import Path
from types import ModuleType,SimpleNamespace

import small_sft62_gradient_batch as baseline
import small_sft62_phase_energy as candidate
import small_sft62_phase_energy_model as model
import small_sft62_phase_energy_bracket as bracket
from energy import BoardEnergy


def test_only_phase_queries_change_with_all_native_math_hashes_and_boundaries_preserved():
    here=Path(candidate.__file__).parent
    for path in (here/'sft.py',here/'research/baseline32k-native-sft-loop-v1.py'):
        original=path.read_text();changed=candidate.transform(original);inverse=changed
        for before,after in reversed(candidate.EDITS):inverse=inverse.replace(after,before,1)
        assert inverse==original and baseline.BLOCK in changed
        assert original.count('energy.snapshot()')-changed.count('energy.snapshot()')==4
        assert '        start = energy.snapshot()\n' in changed and '        stop = energy.snapshot()\n' in changed
        compile(changed,'phase_only_telemetry_change','exec')


def test_unmeasured_phase_is_null_and_does_not_query_genuine_update_energy(tmp_path):
    class FakeEnergy(BoardEnergy):
        def __init__(self):self.handles={'GPU-test':None};self.calls=0
        def snapshot(self):
            self.calls+=1
            return dict(monotonic_seconds=float(self.calls),millijoules={'GPU-test':1000*self.calls})
    energy=FakeEnergy();start=energy.snapshot();record=candidate.Recorder()
    phase=record(energy,1.25,2.5)
    assert energy.calls==1 and phase['joules'] is phase['mean_gpu_board_watts'] is None
    assert phase['per_gpu_joules']=={'GPU-test':None} and phase['seconds']==1.25
    step=energy.interval(start,energy.snapshot())
    assert step['joules']==1 and step['mean_gpu_board_watts']==1 and energy.calls==2
    record.write(tmp_path,0)


def test_full_main_keeps_inline_validation_and_owned_phase_recorder():
    here=Path(candidate.__file__).parent;source=(here/'sft.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    text=ast.get_source_segment(source,node)+'\n';filename='<phase-energy-CPU-native-main>'
    linecache.cache[filename]=(len(text),None,text.splitlines(True),filename)
    module=ModuleType('phase_energy_CPU_native');exec(compile(text,filename,'exec'),vars(module))
    runner=SimpleNamespace(load=lambda *a:module);candidate.install_runner(runner)
    loaded=runner.load(Path('sft.py'),'phase_energy_CPU_native')
    assert type(loaded.main.__globals__['_phase_energy_record']) is candidate.Recorder
    assert baseline.BLOCK in inspect.getsource(loaded.main)
    compile(model.rewrite((here/'small_sft_forward_cache_run.py').read_text()),'phase_energy_model_recipe','exec')
    compile(bracket.source(),'phase_energy_model_bracket','exec')
