"""Default-off two-layer SAC extension for the selected E2B SFT recipe."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

EXTRA_LAYERS = (15, 17)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extend(contexts, metadata, text):
    policy = inspect.getclosurevars(contexts).nonlocals['policy']
    selected_mm = inspect.getclosurevars(policy).nonlocals['selected_mm']
    pointers = inspect.getclosurevars(selected_mm).nonlocals['pointers']
    observer = inspect.getclosurevars(contexts).nonlocals['ReplayObserver']
    if inspect.getclosurevars(inspect.unwrap(observer.__torch_dispatch__)).nonlocals['selected_mm'] is not selected_mm:
        raise ValueError('Original save/replay decisions no longer share their selector')
    if type(pointers) is not set:
        raise ValueError('Original frozen-weight pointer selector changed')
    before = len(pointers)
    for index in EXTRA_LAYERS:
        if metadata['projections'][index] != ('down_proj',):
            raise ValueError('Extra layer already has a different cache decision')
        weights = [getattr(text.layers[index].mlp, name).weight for name in ('gate_proj', 'up_proj')]
        if any(weight.requires_grad or weight.data_ptr() in pointers for weight in weights):
            raise ValueError('Only previously uncached frozen products may be added')
        pointers.update(weight.data_ptr() for weight in weights)
        metadata['projections'][index] = ('gate_proj', 'up_proj', 'down_proj')
    if len(pointers) != before + 4:
        raise ValueError('Expected four distinct additional frozen products')
    return before, len(pointers)


def install(cache, arm, witness):
    original = cache.configure
    def configure(text, mode):
        if mode != 'mlp_window_capacity' or text.config.hidden_size != 1536 or len(text.layers) != 35:
            raise ValueError('Only the original 35-layer E2B capacity recipe is supported')
        contexts, metadata = original(text, mode)
        capacity = metadata['device_capacity_bytes']
        changed = arm == 'extra2' and capacity <= 28 * 2**30
        if changed:
            for index in EXTRA_LAYERS:
                mlp = text.layers[index].mlp
                if mlp.intermediate_size != 12288 or any(tuple(getattr(mlp, name).weight.shape) != (12288, 1536)
                        for name in ('gate_proj', 'up_proj')):
                    raise ValueError('Actual two wide-layer frozen-weight geometry differs')
            before, after = extend(contexts, metadata, text)
        else:
            before = after = sum(len(names) for names in metadata['projections'].values())
        witness.update(configure_calls=witness.get('configure_calls', 0) + 1,
            capacity_bytes=capacity, added_projection_count=after-before,
            added_layers=list(EXTRA_LAYERS) if changed else [], original_context_factory_reused=True)
        return contexts, metadata
    cache.configure = configure
    def restore():
        cache.configure = original
        witness['original_configure_restored'] = True
    return restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cache-arm', choices=('native', 'extra2'))
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'framework_imports': [], 'GPU_calls': 0})); return
    if not args.plan or not args.output or not args.cache_arm:
        raise ValueError('Explicit admitted plan, output and arm required')
    plan = json.loads(args.plan.read_text())
    if plan['dispatch_admitted'] is not True or plan['cache_arm'] != args.cache_arm or plan['norm_arm'] != 'fused':
        raise ValueError('Root admission of the selected Norm recipe is required')
    for path, digest in plan['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Frozen source changed: ' + path)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import selective_checkpointing as cache
    spec = importlib.util.spec_from_file_location('_extra_cache_norm', plan['norm_entry'])
    norm = importlib.util.module_from_spec(spec); spec.loader.exec_module(norm)
    witness, completed = {}, False
    restore = install(cache, args.cache_arm, witness)
    try:
        sys.argv = [plan['norm_entry'], '--run', '--plan', str(args.plan), '--norm-arm', 'fused', '--output', str(args.output)]
        norm.main(); completed = True
    finally:
        restore()
        if witness.get('configure_calls') != 1:
            completed = False
        witness.update(schema='e2b_extra_mlp_cache_runtime_v1', rank=int(os.environ['LOCAL_RANK']),
            completed=completed, cache_arm=args.cache_arm, plan_sha256=sha(args.plan),
            entry_sha256=sha(__file__), original_SFT_source_forks=0, automatic_promotion=False)
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ('extra-mlp-cache-runtime-rank' + os.environ['LOCAL_RANK'] + '.json')).open('x') as stream:
            json.dump(witness, stream, indent=2, allow_nan=False); stream.write('\n')
        if not completed:
            raise RuntimeError('Original selected training did not complete its cache contract')


if __name__ == '__main__':
    main()
