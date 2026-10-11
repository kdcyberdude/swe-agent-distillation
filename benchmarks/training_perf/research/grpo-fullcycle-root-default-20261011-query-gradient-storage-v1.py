"""Default-off exact32K attention with query gradients stored directly in BF16."""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = HERE / 'sft31-32k-context-resume-20261011-attention-candidate-v1.py'
PIN = '97ca32a3daf20bd61e36e9cfaf6bf95414f9a936f2c3d2cf5970e81fe3451a84'


def base():
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != PIN:
        raise ValueError('Frozen original large32K attention')
    spec = importlib.util.spec_from_file_location('original_large32k', BASE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources():
    original = base()
    provider = original.provider()
    core, pointwise = original.sources(provider)
    old = core
    seams = [('dq = torch.zeros_like(q,dtype=torch.float32)', 'dq = torch.zeros_like(q,dtype=torch.bfloat16)'),
        ('return dq.to(torch.bfloat16),dk.to(torch.bfloat16),dv.to(torch.bfloat16)',
         'return dq,dk.to(torch.bfloat16),dv.to(torch.bfloat16)')]
    for before, after in seams:
        if core.count(before) != 1:
            raise ValueError('Exact query-storage seam: ' + before)
        core = core.replace(before, after, 1)
    inverse = core
    for before, after in reversed(seams):
        inverse = inverse.replace(after, before, 1)
    if inverse != old or core.count('dq[:,head:head+groups,start:end].copy_(') != 1:
        raise ValueError('Whole inverse and single final query store required')
    ast.parse(core)
    return core, pointwise, provider


def create(torch, *, enabled=False):
    if not enabled:
        raise ValueError('Root admission required')
    core, pointwise, provider = sources()
    namespace = {}
    exec(compile(pointwise, __file__ + ':geometry', 'exec'), namespace)
    module = ModuleType('query_gradient_BF16_storage')
    module.__dict__['_fused_pack'] = namespace['_pointwise'](torch, provider._bind_kernel())
    exec(compile(core, __file__ + ':core', 'exec'), module.__dict__)
    return provider._load('fill').create(torch, module.create(torch, enabled=True), enabled=True)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
