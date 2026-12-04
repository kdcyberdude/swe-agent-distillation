import ast
import inspect
import linecache
from pathlib import Path
from types import ModuleType,SimpleNamespace

import torch

import small_sft62_gradient_batch as native
import small_sft62_gradient_abba as abba
import small_sft62_gradient_abba_model as model
import small_sft62_gradient_abba_run as diagnostic


def test_blocks_cancel_linear_trends_and_every_native_training_check_stays_active(tmp_path):
    for block in range(7):
        steps=list(range(5+4*block,9+4*block))
        ref=[i for i in steps if abba.sampled(i)];cand=[i for i in steps if not abba.sampled(i)]
        assert len(ref)==len(cand)==2 and sum(ref)==sum(cand)
    validation=abba.Validation();parameters=[SimpleNamespace(grad=torch.randn(3,7,dtype=torch.bfloat16))]
    for i in range(33):
        before=native.native(torch,parameters,['lora_A'],True,i,'cpu')
        after=validation(torch,parameters,['lora_A'],True,i,'cpu')
        assert torch.equal(before[1],after[1]) and before[3]==after[3]
        assert (after[0] is not None)==abba.sampled(i)
    assert validation.calls==33 and validation.unhashed_calls==14
    validation.write(tmp_path,0)


def test_declared_statistics_detect_effect_under_linear_drift_and_reject_null():
    signal={i:1+.002*i+(.01 if abba.sampled(i) else 0) for i in range(5,33)}
    result=diagnostic.statistics(signal)
    assert result['performance_gate_passed'] and abs(result['mean_saving_seconds']-.01)<1e-14
    assert result['one_sided_exact_sign_randomization_p']<=.05
    assert not diagnostic.statistics({i:1+.002*i for i in range(5,33)})['performance_gate_passed']


def test_complete_native_main_selects_ABBA_and_adds_only_host_interval_marks():
    here=Path(abba.__file__).parent;source=(here/'sft.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    text=ast.get_source_segment(source,node)+'\n';filename='<ABBA-CPU-native-main>'
    linecache.cache[filename]=(len(text),None,text.splitlines(True),filename)
    module=ModuleType('ABBA_CPU_native');exec(compile(text,filename,'exec'),vars(module))
    runner=SimpleNamespace(load=lambda *a:module);abba.install_runner(runner)
    loaded=runner.load(Path('sft.py'),'ABBA_CPU_native')
    assert type(loaded.main.__globals__['_gradient_validation']) is abba.Validation
    actual=inspect.getsource(loaded.main)
    assert '_abba_start_ns' in actual and '_abba_stop_ns' in actual
    assert 'p.grad.mul_(min(1., 1. / norm))' in actual and 'optimizer.step()' in actual
    compile(model.rewrite((here/'small_sft_forward_cache_run.py').read_text()),'ABBA_full_recipe','exec')
