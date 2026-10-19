import ast
from copy import deepcopy
from pathlib import Path

import pytest

from inference_adk_qat_quality import COUNTS, summary
from inference_adk_qat_quality_stats import assess


@pytest.mark.parametrize('corruption', [None, 'pass_flag', 'loss_margin'])
def test_actual_audit_gate_preserves_inconclusive_zero_margin_result(corruption):
    source = Path(__file__).resolve().parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/audit_mtp4_quality_v413.py'
    function = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'audit')
    # Exercise the actual derived statistical gate without fabricating a GPU
    # receipt or rerunning generation/grading. Identical finite scores remain
    # inconclusive; either a forged pass flag or positive loss margin must fail.
    statements = []
    for node in function.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'paired' for t in node.targets):
            statements.append(node)
        if isinstance(node, ast.Assert) and any(isinstance(n, ast.Subscript) and
                isinstance(n.value, ast.Name) and n.value.id == 'summary' and
                isinstance(n.slice, ast.Constant) and n.slice.value in ('paired_quality', 'paired_quality_passed')
                for n in ast.walk(node)):
            statements.append(node)
    assert len(statements) == 3
    keys = {(kind, i) for kind, n in COUNTS.items() for i in range(n)}
    rows = [dict(dataset=kind, index=i, reference_passed=True, passed=True) for kind, i in keys]
    value = deepcopy(summary(rows, keys, 'candidate'))
    assert value['complete'] and value['paired_quality']['verdict'] == 'inconclusive'
    assert not value['paired_quality_passed']
    if corruption == 'pass_flag':
        value['paired_quality_passed'] = True
    elif corruption == 'loss_margin':
        value['paired_quality']['noninferiority_margin_percentage_points'] = .1
    namespace = dict(rows=rows, COUNTS=COUNTS, reference={'bound': True}, summary=value, assess=assess)
    code = compile(ast.Module(body=statements, type_ignores=[]), str(source), 'exec')
    if corruption:
        with pytest.raises(AssertionError):
            exec(code, namespace)
    else:
        exec(code, namespace)
        assert not namespace['paired']['paired_quality_passed']
