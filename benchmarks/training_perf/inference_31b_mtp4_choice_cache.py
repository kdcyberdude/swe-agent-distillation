"""Seed validated native autotune choices into a changed configuration's private cache."""
import fcntl
from functools import wraps
import hashlib
import json
import os
from pathlib import Path


def selected(value):
    return {k: v for k, v in value.items() if k not in ('time_taken_ms', 'triton_cache_hash')}


def seed(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.choice_seed.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for row in rows:
            relative = Path(row['relative'])
            if relative.is_absolute() or '..' in relative.parts or len(relative.parts) != 2 or relative.suffix != '.best_config':
                raise ValueError('Require unchanged native content-keyed relative cache names')
            path = root/relative
            if path.exists():
                if selected(json.loads(path.read_text())) != selected(row['value']):
                    raise ValueError('Existing private cache changed the validated kernel choice')
            else:
                path.parent.mkdir(exist_ok=True)
                with path.open('x') as stream:
                    stream.write(json.dumps(row['value'])+'\n')


def seed_model(model):
    from vllm import envs
    from vllm.compilation.caching import aot_compile_hash_factors
    from vllm.compilation.decorators import _model_hash_key

    if not envs.VLLM_USE_AOT_COMPILE:
        raise ValueError('Require the retained native AOT cache layout')
    source = Path('/kaggle/working/kernel_choice_input.json')
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != os.environ['GEMMA31B_KERNEL_CHOICE_INPUT_SHA256']:
        raise ValueError('Validated compiler-choice input changed')
    name = type(model).__name__
    rows = json.loads(data)[name]
    if len(rows) != {'Gemma4Model': 125, 'Gemma4MTP': 5}[name]:
        raise ValueError('Require the complete predeclared target/assistant choices')
    factors = aot_compile_hash_factors(model.vllm_config)
    factors.append(_model_hash_key(model.forward))
    key = hashlib.sha256(str(factors).encode()).hexdigest()
    cache = Path(envs.VLLM_CACHE_ROOT)
    if cache != Path('/kaggle/working/cache/vllm'):
        raise ValueError('Only the new private run cache may be seeded')
    root = cache/'torch_compile_cache/torch_aot_compile'/key/'inductor_cache'
    seed(root, rows)
    receipt = source.parent/'kernel_choice_seeds'
    receipt.mkdir(exist_ok=True)
    (receipt/f'{os.getpid()}_{name}.json').write_text(json.dumps(dict(model=name,
        cache=str(root), input_sha256=hashlib.sha256(data).hexdigest(),
        entries=len(rows), native_content_keys_preserved=True), indent=2)+'\n')


def install():
    import torch
    from vllm.model_executor.models.gemma4 import Gemma4Model
    from vllm.model_executor.models.gemma4_mtp import Gemma4MTP

    for cls in (Gemma4Model, Gemma4MTP):
        native = cls.__call__
        @wraps(native)
        def call(self, *args, _native=native, **kwargs):
            if not torch.compiler.is_compiling() and not getattr(self, '_gemma31b_choices_seeded', False):
                seed_model(self)
                self._gemma31b_choices_seeded = True
            return _native(self, *args, **kwargs)
        cls.__call__ = call
