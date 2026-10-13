"""Default-off derivative of the retained native B2 first-prefill control."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
F = HERE/'rl32k_baseline_audit_20261012'
ORIGINAL = HERE/'baseline32k-large-first-prefill-witness-worker-v1.py'
ORIGINAL_SHA = 'b7a0a7a36b30592bb8f38f9870d47613db360d5ceedafc524abe3fbe83634a15'
NATIVE_RENDER_SHA = 'b2f1c83b7dafb036776ca5a9732f4408e9d1e99279c6b17fcb11de59f2817684'


def original():
    path = Path('/input/original-first-prefill-worker-v1.py')
    if not path.exists(): path = ORIGINAL
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ORIGINAL_SHA
    support = Path('/input') if Path('/input/large_sustained_support_v4.py').exists() else F
    if str(support) not in sys.path: sys.path.insert(0, str(support))
    spec = importlib.util.spec_from_file_location('_native_first_prefill_control_v1', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def transform(source):
    assert hashlib.sha256(source.encode()).hexdigest() == NATIVE_RENDER_SHA
    changes = []
    pairs = [
        (';restore_prefill_memory=None', ';restore_prefill_memory=None;restore_joint_prefill=None'),
        ('rl32k_longbench_large_actual_v4', 'baseline32k_large_online_joint_first_prefill_actual_v1'),
        ('MAX_SECONDS=2400', 'MAX_SECONDS=180'),
        ("'Root-owned2400s sustained consumer bound'", "'Root-owned180s allocation-only first-prefill bound'"),
        ("        from gemma512_attention_router_v2 import install_gemma512_router\n        restore_attention=install_gemma512_router(torch,result)",
         "        from joint_first_prefill_binding import install as install_joint_prefill, PrefillComplete\n        restore_joint_prefill=install_joint_prefill(torch,model,result)"),
        ('            train_result=trainer.train()',
         "            try:\n                trainer.train()\n            except PrefillComplete:\n                assert result['joint_first_prefill']['native_entire_model_prefill_returned'] is True\n                assert result['joint_first_prefill']['explicit_stop_issued'] is True\n            else:\n                raise AssertionError('Native generation returned without the declared first-prefill stop')"),
        ('        if restore_prefill_memory is not None:restore_prefill_memory()',
         '        if restore_prefill_memory is not None:restore_prefill_memory()\n        if restore_joint_prefill is not None:restore_joint_prefill()'),
    ]
    # Remove only the now-unreachable trained-result branch. Its complete bytes
    # are retained in the inverse receipt; no native preparation is rewritten.
    begin = source.index('        result.update(actual_global_step=int(trainer.state.global_step),trainer_metrics=train_result.metrics,')
    end = source.index('    except BaseException as error:', begin)
    before = source[begin:end]
    after = """        assert int(trainer.state.global_step)==0 and not result['steps'] and not result['loss_inputs'] and not result['reward_groups']
        assert result['verified_genuine_GRPO_updates']==0
        assert len(result['generation'])==1 and result['generation'][0]['status']=='entered'
        result.update(actual_global_step=0,actual_optimizer_calls=0,actual_completed_generation_calls=0,
            actual_completed_reward_groups=0,actual_completed_learner_calls=0,
            per_device_max_Torch_allocated_bytes={str(d):torch.cuda.max_memory_allocated(d) for d in range(len(UUIDS))},
            per_device_max_Torch_reserved_bytes={str(d):torch.cuda.max_memory_reserved(d) for d in range(len(UUIDS))},
            stage='first_entire_model_prefill_complete',passed=True,trained=False,
            scope='Joint D256 streamed and owned D512 online forward diagnostic first native B2/S31488 model prefill, original complete mask verdict and native cache construction. Stop after original decoder+LM-head return, before sampling/decode/rewards/learner/Adam. No full generation, update, numerical/training quality, speed, MFU or bandwidth qualification.')
"""
    pairs.append((before, after))
    changed = source
    for before, after in pairs:
        assert changed.count(before) == 1, before[:120]
        changed = changed.replace(before, after, 1)
        changes.append(dict(before=before, after=after))
    inverse = changed
    for item in reversed(changes):
        assert inverse.count(item['after']) == 1
        inverse = inverse.replace(item['after'], item['before'], 1)
    assert inverse == source
    compile(changed, '<joint native first-prefill>', 'exec', dont_inherit=True)
    return changed, changes


def render_worker(control=None):
    source, path, changes = original().render_worker(control)
    changed, delta = transform(source)
    return changed, path, changes+delta


def worker():
    native = original().worker
    assert not native.__code__.co_freevars
    globals_copy = dict(native.__globals__); globals_copy['render_worker'] = render_worker
    private = types.FunctionType(native.__code__, globals_copy, native.__name__, native.__defaults__, native.__closure__)
    assert private.__code__ is native.__code__ and native.__globals__['render_worker'] is not render_worker
    return private()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--inside', action='store_true')
    if parser.parse_args().inside: raise SystemExit(worker())
    print('{"default_off":true,"framework_GPU_Docker_calls":0}')
