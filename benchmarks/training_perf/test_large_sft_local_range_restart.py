"""Rebuild provenance must not relax the operation's fixed numerical gates."""
from copy import deepcopy
import ast
import json

import pytest

from benchmarks.training_perf import large_sft_local_range_restart as restart
from benchmarks.training_perf.large_sft_capture_oracle_probe import PREDECLARED_POLICY


def fresh_plan(tmp_path):
    capture=tmp_path/'capture.json'
    record=dict(schema='large_sft_local_range_fresh_capture_v1',complete=True,methods_restored=True,layer=0,window=1024,scale=1.,dropout=0.,
        updates=0,model_exported=False,source_sha256={},tensors={key:{'path':key} for key in ('Q','K','V')})
    capture.write_text(json.dumps(record))
    return dict(devices=[3,0],lengths=restart.probe.LENGTHS,worker_seconds=180,GPU_cap_bytes=8*2**30,host_bound_GiB=8,
        timing_rotations=7,updates=0,early_two_primary_speedup=.95,fresh_capture=dict(path=str(capture),sha256=restart.parent.base.sha(capture)),
        policy=deepcopy(PREDECLARED_POLICY),capture=record['tensors'],source_sha256={})


def test_capture_bootstrap_keeps_native_model_path_and_checkpoint_scales():
    source=restart.source()
    assert "source is None and name.endswith('layer_scalar')" in source
    assert 'cap=(28 if card==5 else 22)*2**30' in source and 'signal.alarm(180)' in source
    assert 'return _capture({**globals(),**locals()})' in source and 'torch.autograd.grad' not in source
    assert "torch.nn.init.kaiming_uniform_" in source and "value=torch.zeros(target.shape,dtype=torch.float32)" in source
    assert source.index("root=root*policy.text_model.embed_tokens.embed_scale")<source.index('return _capture(')


def test_generated_capture_scope_includes_imported_global_bindings():
    generated=ast.parse(restart.source()).body[0]
    returned=next(node for node in generated.body if isinstance(node,ast.Return))
    minimal=ast.parse('def bootstrap():\n    local_only=3\n').body[0]
    minimal.body.append(returned);module=ast.fix_missing_locations(ast.Module(body=[minimal],type_ignores=[]))
    norms=object();weights=object();namespace=dict(norms=norms,weights=weights,_capture=lambda scope:scope)
    exec(compile(module,'generated_capture_scope_regression','exec'),namespace)
    scope=namespace['bootstrap']()
    assert scope['norms'] is norms and scope['weights'] is weights and scope['local_only']==3


def test_fresh_capture_can_restart_without_retired_operation(tmp_path):
    plan=fresh_plan(tmp_path);assert restart.probe.validate_plan(plan) is plan


def test_restarted_screen_keeps_original_fixed_tolerances(tmp_path):
    plan=fresh_plan(tmp_path);plan['policy']['relative_L2_max']['Y']=.02
    with pytest.raises(AssertionError):restart.probe.validate_plan(plan)


def test_unrestored_capture_is_not_admitted(tmp_path):
    plan=fresh_plan(tmp_path);path=tmp_path/'capture.json';record=json.loads(path.read_text());record['methods_restored']=False
    path.write_text(json.dumps(record));plan['fresh_capture']['sha256']=restart.parent.base.sha(path)
    with pytest.raises(AssertionError):restart.probe.validate_plan(plan)


def test_changed_capture_cannot_reuse_its_old_reference(tmp_path):
    plan=fresh_plan(tmp_path);path=tmp_path/'capture.json';path.write_text(path.read_text()+'\n')
    with pytest.raises(AssertionError):restart.probe.validate_plan(plan)
