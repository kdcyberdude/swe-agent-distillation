import ast
import hashlib
import inspect
from pathlib import Path
import textwrap
from types import SimpleNamespace

import pytest

import inference_31b_request_pipeline as pipeline


def test_native_function_changes_only_two_admission_predicates():
    source = inspect.getsource(pipeline.Scheduler.schedule)
    assert hashlib.sha256(source.encode()).hexdigest() == pipeline.NATIVE_SCHEDULE_SHA256
    native = ast.parse(textwrap.dedent(source))
    # Intercept compilation to inspect the actual native AST, without scheduling GPUs.
    captured = []
    namespace = dict(pipeline.capped_schedule.__globals__)
    builtin_compile = compile
    def capture(tree, filename, mode):
        captured.append(tree)
        return builtin_compile(tree, filename, mode)
    namespace['compile'] = capture
    from types import FunctionType
    fn = FunctionType(pipeline.capped_schedule.__code__, namespace)
    fn(pipeline.Scheduler.schedule)
    changed = captured[0]
    count = 0
    for node in ast.walk(changed):
        if isinstance(node, ast.While) and isinstance(node.test, ast.BoolOp) and len(node.test.values)==2:
            if ast.unparse(node.test.values[-1]) == 'not num_scheduled_tokens':
                node.test = node.test.values[0]
                count += 1
    assert count==2 and ast.dump(native,include_attributes=False)==ast.dump(changed,include_attributes=False)


def test_rejects_native_source_drift(monkeypatch):
    monkeypatch.setattr(pipeline,'NATIVE_SCHEDULE_SHA256','changed')
    with pytest.raises(ValueError,match='source changed'):
        pipeline.capped_schedule(pipeline.Scheduler.schedule)


def test_round_robin_preserves_live_list_and_unscheduled_requests():
    requests = [SimpleNamespace(request_id=str(i)) for i in range(6)]
    identity = id(requests)
    for i in range(12):
        selected = str(i%6)
        assert requests[0].request_id==selected
        pipeline.rotate_after_scheduled(requests,{selected:1})
        assert id(requests)==identity and {r.request_id for r in requests}==set(map(str,range(6)))
    pipeline.rotate_after_scheduled(requests,{})
    assert requests[0].request_id=='0'
    with pytest.raises(ValueError,match='multiple requests'):
        pipeline.rotate_after_scheduled(requests,{'0':1,'1':1})


@pytest.mark.parametrize('v2,batches',[(False,6),(True,6),(True,7)])
def test_preserves_actual_qualified_V2_runner_and_feedback_queue(v2,batches):
    config=SimpleNamespace(use_v2_model_runner=v2,max_concurrent_batches=batches)
    if v2 and batches==7:
        pipeline.validate_runner(config)
    else:
        with pytest.raises(ValueError,match='qualified native V2'):
            pipeline.validate_runner(config)
