import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest


def fixture(root):
    mode, steps = root/'mode.json', root/'steps.jsonl'
    class Native:
        def schedule(self, throttle_prefills=False):
            self.calls.append(('native', self.max_num_scheduled_tokens, throttle_prefills))
            if self.fail:
                raise RuntimeError('native failure')
            return SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={'a': 1})
    def isolated(self, throttle_prefills=False):
        out = Native.schedule(self, throttle_prefills)
        self.calls[-1] = ('isolated', self.max_num_scheduled_tokens, throttle_prefills)
        return out
    def rotate(running, selected):
        running[:] = running[1:]+running[:1]
    parent = ModuleType('inference_31b_request_pipeline')
    parent.MODE, parent.STEPS = mode, steps
    parent.ISOLATED_SCHEDULE, parent.rotate_after_scheduled = isolated, rotate
    parent.RequestPipelineScheduler = Native
    native = ModuleType('vllm.v1.core.sched.async_scheduler'); native.AsyncScheduler = Native
    path = Path(__file__).with_name('inference_31b_isolated_budget.py')
    loader = importlib.util.spec_from_file_location('isolated_budget_CPU', path)
    module = importlib.util.module_from_spec(loader)
    with patch.dict(sys.modules, {'inference_31b_request_pipeline': parent, 'vllm.v1.core.sched.async_scheduler': native}):
        loader.loader.exec_module(module)
    obj = module.IsolatedBudgetScheduler(); obj.max_num_scheduled_tokens = 2048
    obj.running = ['a', 'b']; obj.waiting = []; obj.fail = False; obj.calls = []
    obj.vllm_config = SimpleNamespace(max_concurrent_batches=7)
    return obj, mode, steps


def test_native_and_isolated_budget_restore_and_rotation(tmp_path):
    obj, mode, steps = fixture(tmp_path)
    for isolated in (False, True, False):
        mode.write_text(json.dumps(dict(phase='fixture', isolated=isolated, token_budget=1024)))
        output = obj.schedule(True)
        assert output.num_scheduled_tokens == {'a': 1} and obj.max_num_scheduled_tokens == 2048
    assert obj.calls == [('native', 1024, True), ('isolated', 1024, True), ('native', 1024, True)]
    assert obj.running == ['b', 'a']
    assert [r['isolated'] for r in map(json.loads, steps.read_text().splitlines())] == [False, True, False]


@pytest.mark.parametrize('isolated', [False, True])
def test_exception_restores_capacity_and_preserves_running_order(tmp_path, isolated):
    obj, mode, steps = fixture(tmp_path); obj.fail = True
    mode.write_text(json.dumps(dict(phase='fixture', isolated=isolated, token_budget=1024)))
    with pytest.raises(RuntimeError):
        obj.schedule()
    assert obj.max_num_scheduled_tokens == 2048 and obj.running == ['a', 'b'] and not steps.exists()


def test_undeclared_geometry_rejected_before_execution(tmp_path):
    obj, mode, steps = fixture(tmp_path)
    for isolated, budget in ((1, 1024), (True, 2048), (False, True)):
        mode.write_text(json.dumps(dict(phase='fixture', isolated=isolated, token_budget=budget)))
        with pytest.raises(ValueError):
            obj.schedule()
    assert not obj.calls and not steps.exists() and obj.max_num_scheduled_tokens == 2048
