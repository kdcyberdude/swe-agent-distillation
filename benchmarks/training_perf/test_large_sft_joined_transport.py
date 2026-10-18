import inspect
import textwrap

import pytest

from benchmarks.training_perf import large_sft_joined_wire as wire
from benchmarks.training_perf import large_sft_joined_wire_probe as probe
from benchmarks.training_perf import large_sft_joined_transport_pipeline as worker
from benchmarks.training_perf.test_large_sft_overlap_wire_runtime import fixture


def test_only_two_immediate_joins_and_their_reporting_change_transport():
    inverse=wire.source()
    for before,after in reversed(wire.SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==textwrap.dedent(inspect.getsource(wire.parent.Runtime.execute))
    assert wire.Runtime.__init__ is wire.parent.Runtime.__init__
    assert wire.Runtime.message is wire.parent.Runtime.message


def test_every_request_is_joined_before_the_next_request_or_compute_across_passes():
    api,dist,compiled,events=fixture();runtime=wire.Runtime(api,dist,compiled,0)
    def compute(row,incoming):
        events.append(('compute',row['document']))
        assert bool((incoming==18+row['document']).all())
        return incoming+row['document']+1
    first=runtime.execute(compute)
    assert first['immediate_request_stream_joins']==4 and first['communication_join_policy']==wire.POLICY
    assert first['sends']==first['receives']==first['computes']==2
    for index,event in enumerate(events):
        if event[0] in ('recv','send'):assert events[index+1][0]=='wait'
    assert first['output_slot_reuses']==1 and first['pending_send_reuses']==0
    second=runtime.execute(lambda row,incoming:incoming.clone())
    assert second['passes']==2 and second['immediate_request_stream_joins']==4
    assert second['sends']+second['receives']==8
    assert not runtime.inputs and not runtime.pending_sends


def test_probe_preserves_every_bit_pattern_delay_allocator_and_cleanup_gate():
    assert probe.source().replace(probe.AFTER,probe.BEFORE,1)==probe.parent.source()
    assert probe.run.__globals__['transport'].Runtime is wire.Runtime
    assert probe.run.__globals__['validate_plan'] is probe.parent.parent.validate_plan
    assert probe.run.__globals__['_canary'] is probe.parent.canary


def test_model_changes_only_runtime_constructor_and_preserves_native_math_and_guards():
    assert worker._worker.__code__ is worker.parent._worker.__code__
    assert worker.rank_main.__code__ is worker.parent.rank_main.__code__
    assert worker._worker.__globals__['_resident'] is worker.parent.resident
    assert worker._worker.__globals__['_record_stage_profile'] is worker.parent.record_profile
    assert worker.Overlap.execute is worker.training.Overlap.execute
    assert worker.Overlap.timed is worker.training.Overlap.timed
    assert worker.Overlap.__init__.__code__ is worker.initialize.__code__
    assert worker.Overlap.__init__.__globals__['wire'].Runtime is wire.Runtime
    assert worker._validate.__code__ is worker.parent.validate_results.__code__
    assert worker._validate.__globals__['validate_plan'] is worker.validate_plan
    assert worker._readout.__globals__['validate_results'] is worker.validate_results


def test_changed_objective_is_rejected_before_admission(monkeypatch,tmp_path):
    previous=dict(operation={'global_target_tokens':2027})
    monkeypatch.setattr(worker.parent,'reference',lambda record:previous)
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    with pytest.raises(AssertionError,match='preserve recipe'):
        worker.validate_plan(dict(artifact_directory=str(tmp_path/'trial'),job_label='trial',
            joined_transport_control_plan={},operation={'global_target_tokens':2028}))


def test_artifact_root_is_rejected_before_reading_a_plan(tmp_path):
    with pytest.raises(AssertionError,match='Per-run artifact'):
        worker.validate_plan(dict(artifact_directory=str(tmp_path),job_label='trial'))
