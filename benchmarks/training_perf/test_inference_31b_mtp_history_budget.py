"""Exercise budget restoration and the native callback without importing CUDA."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

tree=ast.parse(Path(__file__).with_name('inference_31b_mtp_history_budget.py').read_text())
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='schedule_1K')
namespace={};exec(compile(ast.Module(body=[function],type_ignores=[]),'<budget>','exec'),namespace)
schedule_1K=namespace['schedule_1K']


@pytest.mark.parametrize('mode',['native','speculative','error','overflow','wrong_capacity'])
def test_actual_budget_callback_and_restoration(mode):
    scheduler=SimpleNamespace(max_num_scheduled_tokens=1024 if mode=='wrong_capacity' else 2048)
    calls=[]
    def native():
        calls.append(scheduler.max_num_scheduled_tokens)
        assert scheduler.max_num_scheduled_tokens==1024
        if mode=='error':raise RuntimeError('native failed')
        return SimpleNamespace(total_num_scheduled_tokens=1025 if mode=='overflow' else 1000)
    if mode=='error':
        with pytest.raises(RuntimeError):schedule_1K(scheduler,native)
    elif mode in ('overflow','wrong_capacity'):
        with pytest.raises(ValueError):schedule_1K(scheduler,native)
    else:assert schedule_1K(scheduler,native).total_num_scheduled_tokens==1000
    assert scheduler.max_num_scheduled_tokens==(1024 if mode=='wrong_capacity' else 2048)
    assert calls==([] if mode=='wrong_capacity' else [1024])
