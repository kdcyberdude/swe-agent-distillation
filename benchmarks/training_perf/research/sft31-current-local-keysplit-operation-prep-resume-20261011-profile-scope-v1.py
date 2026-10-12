"""Default-off gQ labels on the exact current centered-BF16 fused-pack core.

This is an instrumented diagnostic provider, not a split kernel or timing winner.
No framework is imported here. The admitted caller supplies the original torch.
"""
import hashlib
from pathlib import Path
from types import ModuleType

H = Path(__file__).resolve().parent
NAME = 'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py'
SHA = '2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c'
BEFORE = '                qpart = product(ds_high.reshape(groups*length,nkeys),ds_low.reshape(groups*length,nkeys),gk,"backward")'
AFTER = '''                with torch.profiler.record_function(
                        f"centered_gQ/start{start}/head{head}/M{groups*length}/N{dim}/K{nkeys}/planes2/"
                        f"Astride{tuple(ds_high.stride())}/Bstride{tuple(gk.stride())}"):
                    qpart = product(ds_high.reshape(groups*length,nkeys),ds_low.reshape(groups*length,nkeys),gk,"backward")'''


def provider():
    path = H / NAME
    raw = path.read_bytes()
    if len(raw) > 32768 or hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('Exact current fused-pack provider')
    m = ModuleType('private_current_gQ_scope_provider')
    m.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), vars(m))
    return m


def inverse(source):
    if source.count(AFTER) != 1:
        raise ValueError('One exact gQ diagnostic scope inverse')
    return source.replace(AFTER, BEFORE, 1)


def render():
    original = provider().render()
    if original.count(BEFORE) != 1:
        raise ValueError('One actual current gQ contraction')
    changed = original.replace(BEFORE, AFTER, 1)
    if inverse(changed) != original:
        raise ValueError('Whole current core inverse; only gQ labels added')
    return changed


def create(torch, *, enabled=False):
    if not enabled:
        raise RuntimeError('Current gQ instrumentation requires separate root profile admission')
    original = provider()
    source = render()
    m = ModuleType('private_current_centered_gQ_diagnostic')
    m.__file__ = str(Path(__file__).resolve()) + ':gQ_scope'
    m.__dict__['_fused_pack'] = original._pointwise(torch, original._bind_kernel())
    exec(compile(source, m.__file__, 'exec'), vars(m))
    core = m.create(torch, enabled=True)
    # Same strict flags and primary-error-preserving empty-fill lifecycle.
    return original._load('fill').create(torch, core, enabled=True)
