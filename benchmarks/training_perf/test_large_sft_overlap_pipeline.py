import ast
import inspect
import json
from pathlib import Path

import pytest

from benchmarks.training_perf import large_sft_overlap_pipeline as m


def test_source_preserves_complete_original_reduction_optimizer_and_collector_loop():
    original=m.parent.parent.parent.source();changed=m.source();ast.parse(changed)
    first='                received=routing.route('
    last="        report['prepared_weights_after_close']=weight_cache.report()"
    assert original[original.index(first):original.index(last)]==changed[changed.index(first):changed.index("        report['overlap_cleanup']=execution.close()")]
    first='            for repetition in range(3):'
    last='                losses=[];documents=[];hidden=incoming=final_states=final_gradient=None'
    replacement='                documents,losses=execution.execute(locals())'
    assert original[original.index(first):original.index(last)]==changed[changed.index(first):changed.index(replacement)]
    assert 'for event in schedule.tasks' not in changed and 'external_KV' in changed
    original_loss='loss=-logprobs.sum()*6/2027'
    assert original_loss in original and original_loss in inspect.getsource(m.training.Overlap.execute)
    assert m._worker.__globals__['_record_stage_profile'] is m.record_profile
    assert m._worker.__globals__['_make_execution'] is m.make_execution
    ast.parse(m.audit_source())
    assert 'seconds>=sum(steps)' in m.audit_source() and 'unchanged_hardware_BF16_TFLOPs' in m.audit_source()


def test_candidate_plan_keeps_control_objective_and_requires_real_admissions(tmp_path,monkeypatch):
    def record(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value));return dict(path=str(path),sha256=m.base.sha(path))
    control=dict(mode='pilot',updates=2,minimum_seconds=0,operation=dict(learning_rate=1e-5,gradient_clip=1.),
        cost=dict(worker_seconds=640),token_GPU_MLP=[4],stage_service_profile=True)
    plan={**control,'serialized_control_plan':record('control.json',control),'receive_ahead_overlap':True,'source_sha256':{},
        'token_GPU_MLP':list(m.GPU_MLP),'job_label':'candidate','queue_directory':str(tmp_path/'jobs/candidate')}
    for key in ('mixed_decoder_admission','expandable_wire_admission','six_document_KV_admission'):
        plan[key]=record(key+'.json',dict(admitted=True,source_sha256={},both_architectures_768_packet_and_120_LoRA_checks_passed=True,
            original_FP64_semantic_outlier_policy_unchanged=True,model_allocator_wire_progress_and_storage_admitted=True,all_actual_wire_buffers_expandable=True))
    controls=[]
    def validate_control(value):controls.append(value);return {**value,'_checkpoint_identity_verified':'verified'}
    monkeypatch.setattr(m.parent,'validate_plan',validate_control)
    monkeypatch.setattr(m,'programs',lambda plan:None)
    assert m.validate_plan(plan)=={**plan,'_checkpoint_identity_verified':'verified'} and controls[-1]==control
    for key,value in [('operation',dict(learning_rate=2e-5,gradient_clip=1.)),('cost',dict(worker_seconds=1000)),('mode','sustained'),('queue_directory',str(tmp_path/'jobs/control'))]:
        with pytest.raises(AssertionError):m.validate_plan({**plan,key:value})
    with pytest.raises(AssertionError):m.validate_plan({**plan,'six_document_KV_admission':record('rejected.json',dict(admitted=False))})


def test_failure_retains_traceback_and_allocator_evidence_then_exits_before_peer_shutdown(monkeypatch,capsys):
    events=[];scope=dict(report={})
    monkeypatch.setitem(m.parent._worker.__globals__,'_retain_failure_snapshot',lambda value:events.append('snapshot'))
    scope['publish']=lambda:events.append('publish')
    def exit(code):events.append(('exit',code));raise SystemExit(code)
    monkeypatch.setattr(m.os,'_exit',exit)
    with pytest.raises(SystemExit):
        try:raise AssertionError('retained first failure')
        except AssertionError:m.retain_failure(scope)
    assert events==['snapshot','publish',('exit',1)]
    assert 'AssertionError: retained first failure' in scope['report']['failure_traceback']
    assert 'retained first failure' in capsys.readouterr().err


def test_controller_cleanup_matches_boot_pid_entry_and_plan_before_signaling(tmp_path,monkeypatch):
    plan=tmp_path/'candidate.plan.json';entry=str(Path(m.__file__).absolute());signaled=[]
    for rank,pid in enumerate((123,124,125,126)):
        (tmp_path/f'rank{rank}.boot.json').write_text(json.dumps(dict(rank=rank,pid=pid)))
    commands={123:['python',entry,'--rank','--plan',str(plan)],124:['python',entry,'--rank','--plan','other.plan'],
        125:['python','other.py','--rank','--plan',str(plan)]}
    original=Path.read_bytes
    def read_bytes(path):
        if str(path).startswith('/proc/'):
            pid=int(path.parts[2])
            if pid not in commands:raise FileNotFoundError(path)
            return ('\0'.join(commands[pid])+'\0').encode()
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',read_bytes)
    monkeypatch.setattr(m.os,'kill',lambda pid,signal:signaled.append((pid,signal)))
    m.cleanup_ranks(tmp_path,plan)
    assert signaled==[(123,m.signal.SIGKILL)]
    assert [row['pid'] for row in json.loads((tmp_path/'controller_rank_cleanup.json').read_text())['ranks']]==[123]
