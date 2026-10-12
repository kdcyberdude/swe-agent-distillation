"""Default-off immutable placement-observer bridge with first-prefill witness only."""
import hashlib
import importlib.util
from pathlib import Path
import types

OBSERVER_HOST = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/baseline32k-large-native-placement-observer-candidate-v1.py')
OBSERVER_MOUNT = Path('/input/original-placement-observer-v1.py')
OBSERVER_SHA = 'cde4e85d1d16a77d7d593a23f4a2e2a6edc4d6acbb6a1f6f81af8c09ca3bff1a'
WITNESS_HOST = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/baseline32k-large-first-prefill-memory-witness-candidate-v1.py')
WITNESS_MOUNT = Path('/input/first_prefill_memory_witness.py')
WITNESS_SHA = '27cd71846b3cb85abbf87c18c8fa9ea8e37dce2e738c7e73381de2088f96326c'
NATIVE_RENDER_SHA = '425191b5b781cbde1521efaa913f06f259b3ec1c3092f0c4ce1c83c01880ade8'
PAIRS = [[';measurement_observer=None;restore_attention=None', ';measurement_observer=None;restore_attention=None;restore_prefill_memory=None'], ['            train_result=trainer.train()', '            from first_prefill_memory_witness import install as install_prefill_memory\n            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS\n            restore_prefill_memory=install_prefill_memory(torch,model,ALL_ATTENTION_FUNCTIONS,OUTPUT.parent/"first-prefill-memory.json",list(range(len(UUIDS))),enabled=True)\n            train_result=trainer.train()'], ['        if restore_attention is not None:restore_attention()', '        if restore_prefill_memory is not None:restore_prefill_memory()\n        if restore_attention is not None:restore_attention()']]


def original():
    path = OBSERVER_MOUNT if OBSERVER_MOUNT.exists() else OBSERVER_HOST
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == OBSERVER_SHA
    spec = importlib.util.spec_from_file_location('_original_placement_observer_v1', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def render_worker(control=None):
    witness = WITNESS_MOUNT if WITNESS_MOUNT.exists() else WITNESS_HOST
    assert hashlib.sha256(witness.read_bytes()).hexdigest() == WITNESS_SHA
    source, path, changes = original().render_worker(control)
    assert hashlib.sha256(source.encode()).hexdigest() == NATIVE_RENDER_SHA
    changed = source; delta = []
    for before, after in PAIRS:
        assert changed.count(before) == 1
        changed = changed.replace(before, after, 1)
        delta.append(dict(before=before, after=after))
    inverse = changed
    for before, after in reversed(PAIRS):
        assert inverse.count(after) == 1
        inverse = inverse.replace(after, before, 1)
    assert inverse == source
    compile(changed, '<native first-prefill metadata witness>', 'exec', dont_inherit=True)
    return changed, path, changes + delta


def worker():
    native = original().worker
    assert not native.__code__.co_freevars
    globals_copy = dict(native.__globals__); globals_copy['render_worker'] = render_worker
    private = types.FunctionType(native.__code__, globals_copy, native.__name__, native.__defaults__, native.__closure__)
    assert private.__code__ is native.__code__ and native.__globals__['render_worker'] is not render_worker
    return private()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--inside', action='store_true')
    if parser.parse_args().inside:
        raise SystemExit(worker())
    print('{"default_off":true,"GPU_framework_Docker_calls":0}')
