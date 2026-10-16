"""Measured600s composition: local FlashAttention, SM89 split8, cache23, original MLP."""
from contextlib import contextmanager
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    trainer = load(HERE / 'sft_mfu_20261013/train_v3.py', 'small_sft15_sustained_trainer')
    original_load, original_window = trainer.load, trainer.local_window
    counters = {}

    def selected(path, name):
        if path.name == 'sustained_v3.py':
            return load(HERE / 'small_sft20_sustained_controller_v4.py', name)
        if path.name == 'hybrid_attention_v2.py':
            return load(HERE / 'small_sft20_flash_local.py', name)
        if path.name == 'attention_cache.py':
            cache = load(HERE / 'small_sft20_cache7.py', name)
            binding = cache.binding
            def bounded(torch, gemma, *, enabled, local_layer_count, max_output_bytes):
                if local_layer_count != 16 or max_output_bytes != 2300 * 2**20:
                    raise ValueError('Fixed cache16local+7global composition')
                return binding(torch, gemma, enabled=enabled, local_layer_count=0, max_output_bytes=2000 * 2**20)
            cache.binding = bounded
            return cache
        return original_load(path, name)
    trainer.load = selected

    @contextmanager
    def window(torch, gemma, candidate):
        split = 8 if torch.cuda.get_device_capability()[0] == 8 else 20
        counters['global_splits'] = split
        global_attention = load(HERE / 'small_sft20_global_splits.py', 'small_sft15_global').create(
            torch, splits=split, enabled=True)
        normalizer = load(HERE / 'small_sft20_rmsnorm.py', 'rms20_sustained')
        with normalizer.binding(torch, gemma, enabled=True), original_window(torch, gemma, candidate) as calls:
            registry = gemma.ALL_ATTENTION_FUNCTIONS
            original = registry['sdpa']
            def forward(module, query, key, value, mask, **kwargs):
                if module.is_sliding:
                    return original(module, query, key, value, mask, **kwargs)
                if (mask is not None or module.head_dim != 512 or not module.is_causal
                        or kwargs.get('scaling') != 1. or kwargs.get('dropout', 0.) != 0.
                        or kwargs.get('softcap') is not None or kwargs.get('position_bias') is not None
                        or kwargs.get('output_attentions', False)):
                    raise ValueError('Original unpadded global causal contract required')
                calls['global'] += 1
                return global_attention(query, key, value), None
            registry['sdpa'] = forward
            try:
                yield calls
            finally:
                if registry['sdpa'] is not forward:
                    raise RuntimeError('Global split registry ownership changed')
                registry['sdpa'] = original
    trainer.local_window = window
    trainer.main()
    paths = [Path(__file__), HERE / 'small_sft20_flash_local.py', HERE / 'small_sft20_global_splits.py',
             HERE / 'small_sft20_cache7.py', HERE / 'small_sft20_sustained_controller_v4.py',
             HERE / 'small_sft20_fine_observer_v2.py', HERE / 'small_sft20_rmsnorm.py']
    with (output / f'rank{os.environ["LOCAL_RANK"]}.overrides.json').open('x') as f:
        json.dump(dict(**counters, mlp_chunk=1024, cache_local_layers=0, cache_global_layers=7,
                       cache_limit_bytes=2000 * 2**20, measurement_group_size=3,
                       source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}), f, indent=2)


if __name__ == '__main__':
    main()
