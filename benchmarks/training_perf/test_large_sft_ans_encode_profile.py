import ast

from benchmarks.training_perf import large_sft_ans_encode_profile as profile
from benchmarks.training_perf import large_sft_ans_encode_profile_probe as worker


def test_profile_adds_only_clock_reads_bound_and_metadata_to_original_encoder():
    tree=ast.parse(profile.source());function=tree.body[0]
    def observation(node):
        if isinstance(node,ast.Assert):return isinstance(node.test,ast.Compare) and isinstance(node.test.left,ast.Call) and isinstance(node.test.left.func,ast.Name) and node.test.left.func.id=='len'
        if isinstance(node,ast.Assign):return any(isinstance(t,ast.Name) and t.id.startswith('_t') for t in node.targets)
        return isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='append' and isinstance(node.value.func.value,ast.Attribute) and node.value.func.value.attr=='encode_CPU_profile'
    function.body=[node for node in function.body if not observation(node)]
    assert ast.dump(tree,include_attributes=False)==ast.dump(ast.parse(profile.parent.encode_source()),include_attributes=False)
    assert profile.Backend.decode is profile.parent.Backend.decode


def test_profile_close_keeps_native_report_and_successful_record_count(monkeypatch):
    expected=dict(encoded_records=1,all_owners_closed=True,native_device_allocator=dict(restored=True,live_requested_bytes=0))
    monkeypatch.setattr(profile.parent.Backend,'close',lambda self:expected)
    backend=profile.Backend({});backend.encoded=1;backend.encode_CPU_profile=[dict(record=1,total_seconds=.01)]
    report=backend.close()
    assert all(report[k] is value for k,value in expected.items())
    assert report['encode_CPU_profile']==backend.encode_CPU_profile and report['encode_CPU_profile_maximum_records']==1920


def test_operation_probe_forwards_all_existing_word_invalid_record_and_owner_checks():
    assert worker.run.__code__ is worker.parent.run.__code__
    assert worker.run.__globals__['fields'].Backend is profile.Backend
    assert worker.run.__globals__['_full_fields']==(('gate',21504),('up',21504),('down',5376))
