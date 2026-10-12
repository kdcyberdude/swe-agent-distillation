"""Default-off stock notebook in the new103 cohort, with retained boundary saves."""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

prior = __import__('baseline32k-unsloth-GRPO-reference-worker-v3')
assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() == '78e8290807589b9a52b227dfcfd3564955faed436a4b4abf7abe9b8fed393f91'
LOCK_SHA = '95c98b136dbaaca86967991303c7534867d928b91dd909ac6418af07794a5189'
MAX_OUTPUT = 2*2**30


def runtime_ingress():
    gate = json.loads(Path('/input/runtime-gates.json').read_text())
    assert gate['schema'] == 'baseline32k_unsloth103_runtime_gate_v1'
    assert gate['passed_CPU_install_dependencies'] and gate['selection_count'] == 103
    assert gate['full_hash_lock_sha256'] == LOCK_SHA
    assert gate['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    sources = gate['installed_source_sha256']
    assert {'trl/import_utils.py', 'trl/data_utils.py',
            'transformers/models/gemma4/modeling_gemma4.py'} <= set(sources)
    site = Path('/env/venv/lib/python3.12/site-packages')
    for name, digest in sources.items():
        path = Path(name)
        assert not path.is_absolute() and '..' not in path.parts
        assert hashlib.sha256((site/path).read_bytes()).hexdigest() == digest, name
    return gate


# The stock checkpoint writer already limits each payload, saves only LoRA,
# optimizer/scheduler/trainer/RNG state and records that exact mid-step resume
# is unsupported. Retain every new save; never replace old experiment evidence.
_scope = dict(vars(prior), __file__=__file__, MAX_OUTPUT=MAX_OUTPUT,
              runtime_ingress=runtime_ingress)
exec(compile(ast.parse(inspect.getsource(prior.checkpoint)),
             __file__+':same_checkpoint_writer_larger_declared_budget', 'exec'), _scope)
_checkpoint_writer = _scope['checkpoint']


def checkpoint(model, optimizer, state, torch, np, label, result, scheduler=None):
    _checkpoint_writer(model, optimizer, state, torch, np, label, result, scheduler)
    started = prior.time.monotonic()
    directory = prior.WORK/'checkpoints'/label
    for path in directory.iterdir():
        with path.open('rb') as handle:
            prior.os.fsync(handle.fileno())
    for path in (directory, directory.parent, directory.parent.parent):
        fd = prior.os.open(path, prior.os.O_RDONLY | prior.os.O_DIRECTORY)
        try:
            prior.os.fsync(fd)
        finally:
            prior.os.close(fd)
    row = result['checkpoints'][-1]
    row['fsync_seconds'] = prior.time.monotonic()-started
    row['seconds'] += row['fsync_seconds']
    row['durability'] = 'All checkpoint files and ancestor directories fsynced; filesystem/hardware persistence still depends on the host.'


_scope['checkpoint'] = checkpoint
_original = inspect.getsource(prior.run)
_pairs = [
    ('BASELINE32K_UNSLOTH_GRPO_REFERENCE_ROOT_ALLOWED',
     'BASELINE32K_UNSLOTH_GRPO_REFERENCE103_ROOT_ALLOWED'),
    ("    assert not OUTPUT.exists()",
     "    assert not OUTPUT.exists()\n    runtime_gate = runtime_ingress()"),
    ("schema='baseline32k_unsloth_GRPO_reference_actual_v3'",
     "schema='baseline32k_unsloth_GRPO_reference_actual_v4', runtime_gate=runtime_gate, "
     "library_cohort='new103 TF5.8; interrupted101 TF5.5 remains separate', "
     "intermediate_checkpoint_steps=[20,40,60,80], "
     "checkpoint_timing_scope='Boundary saves occur outside individual step wall; whole training wall includes them.'"),
    ('                control.should_save=False;publish();return control',
     "                control.should_save=False\n"
     "                result['trainer_log_history']=list(state.log_history)\n"
     "                if state.global_step in (20,40,60,80):\n"
     "                    checkpoint(model,kwargs['optimizer'],state,torch,np,"
     "'step-'+str(state.global_step),result,kwargs.get('lr_scheduler'))\n"
     '                publish();return control'),
    ('initial_hash_rng_control_and_standard_final_adapter_optimizer_rng',
     'initial_hash_rng_control_and_retained_every20_step_and_final_adapter_optimizer_rng'),
    ('Actual original100-step/default4096 matrix GRPO with declared localRO/compat/audit/eval changes.',
     'Actual original100-step/default4096 matrix GRPO in explicitly separate103/TF5.8 cohort, '
     'with declared localRO/compat/audit/eval and every20-step durable checkpoint controls.'),
]
_changed = _original
for before, after in _pairs:
    assert _changed.count(before) == 1, before
    _changed = _changed.replace(before, after)
_inverse = _changed
for before, after in reversed(_pairs):
    _inverse = _inverse.replace(after, before)
assert _inverse == _original
exec(compile(ast.parse(_changed), __file__+':retained_boundary_saves', 'exec'), _scope)
run = _scope['run']

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    if parser.parse_args().inside:
        raise SystemExit(run())
    print('{"default_off":true,"frameworks_GPU_Docker_calls":0,"notebook_math_unchanged":true,"source_inverse":true}')
