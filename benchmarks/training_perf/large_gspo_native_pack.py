"""SFT native-order forward/joined dual-BF16 VJP for generated GSPO lengths.

Only length admission changes. The existing min(end,T) blocks own every real
query row; causal/sliding masks, arithmetic and output shapes stay unchanged.
"""
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

ROOT = Path(os.environ.get('RL_BASELINE_REPO_ROOT', Path(__file__).resolve().parents[2]))
HERE = ROOT / 'benchmarks/training_perf'
sys.path.insert(0, str(HERE))
import large_sft_native_pack_forward as forward
import large_sft_joined_pack256_attention as backward


def sources():
    spec = importlib.util.spec_from_file_location('gspo_native_pack_upstream', forward.NATIVE)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    core, pointwise, binding = upstream.sources()
    core = forward.transform(core)
    for name, before, after in (
        ('core', forward.SEAMS[2][1], 'not 1 <= q.shape[2] <= 32768'),
        ('pointwise', 'total not in ' + repr(upstream.LENGTHS), 'not 1 <= total <= 32768')):
        source = core if name == 'core' else pointwise
        if source.count(before) != 1:
            raise ValueError('Exact GSPO variable-length admission seam: ' + name)
        changed = source.replace(before, after, 1)
        if changed.replace(after, before, 1) != source:
            raise ValueError('Variable-length admission inverse failed')
        if name == 'core':
            core = changed
        else:
            pointwise = changed
    return core, pointwise, binding


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit GSPO native-pack admission required')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Native SFT GEMMs require CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization')
    core, pointwise, binding = sources()
    namespace = {}
    exec(compile(pointwise, __file__ + ':pointwise', 'exec'), namespace)
    module = ModuleType('gspo_variable_native_pack')
    module.__dict__.update(_probability_pack=forward.packed.probability_pack,
        _fused_pack=namespace['_pointwise'](torch, binding._bind_kernel()))
    exec(compile(core, __file__ + ':forward', 'exec'), module.__dict__)
    native = binding._load('fill').create(torch, module.create(torch, enabled=True), enabled=True)
    result = backward.create(torch, enabled=True)
    result.forward = native.forward
    result.variable_length_admission_only = True
    return result


def source_files():
    names = [
        'large_sft_native_pack_forward.py', 'large_sft_joined_pack256_attention.py',
        'large_sft_joined_pack_attention.py', 'large_sft_joined_attention.py',
        'large_sft_batched_fused_attention.py', 'large_sft_batched_attention.py', 'large_sft_attention.py',
        'research/baseline32k-large-natural-attention-v1.py',
        'research/grpo-fullcycle-root-default-20261011-local-KV-retirement-v1.py',
        'research/grpo-fullcycle-root-default-20261011-query-gradient-storage-v1.py',
        'research/sft31-32k-context-resume-20261011-attention-candidate-v1.py',
        'research/sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py',
        'research/sft31-current-attention-centered-BF16-training-resume-20261010-candidate-v1.py',
        'research/sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-candidate-v1.py',
        'research/sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-candidate-v2.py',
        'research/sft31-current-attention-deterministic-empty-fill-resume-20261010-candidate-v1.py',
    ]
    return [HERE / name for name in names]
