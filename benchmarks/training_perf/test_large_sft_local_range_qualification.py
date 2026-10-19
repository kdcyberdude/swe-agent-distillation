from benchmarks.training_perf import large_sft_local_range_qualification as worker
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_decoder_bootstrap_only_tightens_the_4090_cap():
    from benchmarks.training_perf import large_sft_shared_local_stage_probe as parent
    source=worker.bootstrap_source()
    restored=source.replace('cap=(28 if card==5 else 22)*2**30','cap=(28 if card==5 else 23)*2**30',1)
    assert restored==parent.source()
    assert '_two_documents({**globals(),**locals()})' in source


def decoder_plan(tmp_path):
    records=[]
    for card in (2,5):
        path=tmp_path/f'gpu{card}.json';worker.write(path,dict(physical_gpu=card))
        records.append(dict(path=str(path),sha256=worker.sha(path)))
    return dict(mode='decoder_only',worker_seconds=520,source_sha256={},stage_plans=records)


def test_fresh_decoder_controller_runs_two_fresh_processes_and_no_wire(tmp_path,monkeypatch):
    calls=[]
    def execute(argv,**kwargs):calls.append(argv);return SimpleNamespace(returncode=0)
    monkeypatch.setattr(worker.subprocess,'run',execute)
    output=tmp_path/'proof';worker.controller(decoder_plan(tmp_path),output);report=worker.read(output/'result.json')
    assert report['complete'] and report['passed'] and report['decoder_only'] and report['wire'] is None
    assert len(calls)==2 and [row['physical_gpu'] for row in report['stages']]==[2,5]
    assert all(row[row.index('--mode')+1]=='stage' for row in calls)


def test_first_decoder_failure_preserved_and_stops_later_work(tmp_path,monkeypatch):
    calls=[]
    def execute(argv,**kwargs):calls.append(argv);return SimpleNamespace(returncode=9)
    monkeypatch.setattr(worker.subprocess,'run',execute);output=tmp_path/'failed'
    with pytest.raises(AssertionError,match='Decoder qualification failed'):worker.controller(decoder_plan(tmp_path),output)
    report=worker.read(output/'result.json')
    assert len(calls)==1 and not report['passed'] and not report['complete'] and report['stages'][0]['exit_code']==9


def test_rebuilt_input_checks_preserve_reported_attention_operation(tmp_path):
    report={};expected={}
    for field,key in (('inputs','document0'),('document1_inputs','document1')):
        path=tmp_path/field;path.write_bytes(key.encode());digest=worker.sha(path)
        report[field]=dict(path=str(path),sha256=digest);expected[key]=digest
    operation=dict(path='qualified_attention_operation',sha256='attention')
    plan=dict(local_range_forward_operation=operation,expected_represented_input_sha256=expected)
    body=ast.parse(inspect.getsource(worker.stage)).body[0].body
    assign=next(n for n in body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='record' for t in n.targets))
    rebuilt=next(n for n in body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='rebuilding' and any(isinstance(x,ast.For) for x in ast.walk(n)))
    update=next(n for n in body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='report' and n.value.func.attr=='update')
    function=ast.parse('def metadata(plan,report):\n    pass\n').body[0]
    function.body=[assign,rebuilt,update,ast.Return(value=ast.Name(id='report',ctx=ast.Load()))]
    module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    scope=dict(Path=Path,sha=worker.sha,rebuilding=True,reused=[],bound={},controls={},__doc__='CPU metadata regression')
    exec(compile(module,'actual_decoder_report_metadata','exec'),scope)
    assert scope['metadata'](plan,report)['local_range_operation']==operation
