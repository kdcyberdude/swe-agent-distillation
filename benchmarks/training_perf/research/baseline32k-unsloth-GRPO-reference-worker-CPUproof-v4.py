"""CPU-only boundary-save dispatch, durability and runtime-ingress regressions."""
import ast
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
worker = importlib.import_module('baseline32k-unsloth-GRPO-reference-worker-v4')
checks = []
assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
assert worker._inverse == worker._original
assert worker._scope['program'] is worker.prior.program
raw = (HERE/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes()
assert worker._scope['program'](raw) == worker.prior.program(raw)
checks.append('Selected original notebook cells and exact inverse unchanged')

audit_node = next(n for n in ast.walk(ast.parse(worker._changed))
                  if isinstance(n, ast.ClassDef) and n.name == 'Audit')
saved = []
result = dict(steps=[{}])
scope = dict(TrainerCallback=object, MAX_STEPS=100, result=result, time=time,
             utc=lambda: 'CPU-proof', model=object(), torch=object(), np=object(),
             checkpoint=lambda *a: saved.append(a), publish=lambda: None)
exec(compile(ast.Module(body=[audit_node], type_ignores=[]), '<actual Audit class>', 'exec'), scope)
audit = scope['Audit']()
optimizer, scheduler = object(), object()
for step in (1, 19, 20, 21, 40, 60, 80, 99, 100):
    audit.step_started = time.monotonic()
    audit.step_UTC = 'CPU-proof'
    state = SimpleNamespace(global_step=step, log_history=[{'step': step}])
    control = SimpleNamespace(should_training_stop=False, should_save=True)
    assert audit.on_step_end(None, state, control,
                             optimizer=optimizer, lr_scheduler=scheduler) is control
    assert not control.should_save and control.should_training_stop == (step == 100)
    assert result['trainer_log_history'] == state.log_history
assert [a[5] for a in saved] == ['step-20', 'step-40', 'step-60', 'step-80']
assert all(a[1] is optimizer and a[7] is scheduler for a in saved)
checks.append('Actual callback saves only20/40/60/80 with real callback optimizer and scheduler')

with tempfile.TemporaryDirectory(prefix='unsloth-reference4-proof-') as temporary:
    root = Path(temporary)
    work = root/'work'
    work.mkdir()
    def tiny_writer(model, optimizer, state, torch, np, label, value, scheduler):
        directory = work/'checkpoints'/label
        directory.mkdir(parents=True)
        (directory/'adapter_model.safetensors').write_bytes(b'CPU fixture, no model tensor')
        (directory/'optimizer_rng.pt').write_bytes(b'CPU fixture, no optimizer tensor')
        value['checkpoints'].append(dict(seconds=0))
    real_fsync = os.fsync
    fsyncs = []
    def observed_fsync(fd):
        fsyncs.append(os.readlink('/proc/self/fd/'+str(fd)))
        real_fsync(fd)
    os_proxy = SimpleNamespace(fsync=observed_fsync, open=os.open, close=os.close,
                              O_RDONLY=os.O_RDONLY, O_DIRECTORY=os.O_DIRECTORY)
    durability = dict(vars(worker), prior=SimpleNamespace(WORK=work, time=time, os=os_proxy),
                      _checkpoint_writer=tiny_writer)
    exec(compile(ast.parse(inspect.getsource(worker.checkpoint)), '<actual durability wrapper>', 'exec'), durability)
    value = dict(checkpoints=[])
    durability['checkpoint'](None, None, None, None, None, 'step-20', value)
    assert len(fsyncs) == 5 and set(fsyncs) == {
        str(work/'checkpoints/step-20/adapter_model.safetensors'),
        str(work/'checkpoints/step-20/optimizer_rng.pt'),
        str(work/'checkpoints/step-20'), str(work/'checkpoints'), str(work)}
    assert value['checkpoints'][-1]['fsync_seconds'] >= 0
    checks.append('Actual durability wrapper fsyncs tiny real files and all three directories')

    site = root/'site'
    names = ['trl/import_utils.py', 'trl/data_utils.py',
             'transformers/models/gemma4/modeling_gemma4.py']
    for name in names:
        (site/name).parent.mkdir(parents=True, exist_ok=True)
        (site/name).write_text('CPU represented source '+name)
    hashes = {name: hashlib.sha256((site/name).read_bytes()).hexdigest() for name in names}
    gate = dict(schema='baseline32k_unsloth103_runtime_gate_v1',
                passed_CPU_install_dependencies=True, selection_count=103,
                full_hash_lock_sha256=worker.LOCK_SHA, boot_id='fixture-boot',
                installed_source_sha256=hashes)
    (root/'boot').write_text('fixture-boot\n')
    def mapped_path(name):
        return {'/input/runtime-gates.json': root/'gate.json',
                '/proc/sys/kernel/random/boot_id': root/'boot',
                '/env/venv/lib/python3.12/site-packages': site}.get(str(name), Path(name))
    ingress = dict(vars(worker), Path=mapped_path)
    exec(compile(ast.parse(inspect.getsource(worker.runtime_ingress)), '<actual source ingress>', 'exec'), ingress)
    (root/'gate.json').write_text(json.dumps(gate))
    assert ingress['runtime_ingress']() == gate
    for key, wrong in [('selection_count', 101), ('full_hash_lock_sha256', 'wrong'),
                       ('boot_id', 'wrong'), ('passed_CPU_install_dependencies', False)]:
        (root/'gate.json').write_text(json.dumps(dict(gate, **{key: wrong})))
        try:
            ingress['runtime_ingress']()
        except AssertionError:
            pass
        else:
            raise AssertionError('Invalid runtime gate accepted: '+key)
    (root/'gate.json').write_text(json.dumps(gate))
    (site/names[0]).write_text('changed source')
    try:
        ingress['runtime_ingress']()
    except AssertionError:
        pass
    else:
        raise AssertionError('Changed installed source accepted')
    checks.append('Actual ingress rejects wrong cohort/lock/boot/installation and changed source')

report = dict(passed=True, CPU_only=True,
              worker_SHA256=hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest(),
              prior_worker_SHA256=hashlib.sha256(Path(worker.prior.__file__).read_bytes()).hexdigest(),
              proof_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              checks=checks, frameworks_GPU_Docker_calls=0,
              model_optimizer_tensor_serialization=False,
              qualification='CPU orchestration regressions only; actual saved payload size, CUDA/runtime, learning and quality remain unqualified.')
output = HERE/'baseline32k-unsloth-GRPO-reference-worker-CPUproof-v4-transport-v2.json'
assert not output.exists()
output.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report))
