"""Local VJP scheduling screen: same16x32 arithmetic with16 instead of8warps."""
import inspect

try:
    from . import large_sft_fused_local_vjp as parent
except ImportError:
    import large_sft_fused_local_vjp as parent

LENGTHS = parent.LENGTHS


def source():
    original = inspect.getsource(parent.create)
    assert original.count('num_warps=8') == 1
    changed = original.replace('num_warps=8','num_warps=16',1)
    assert changed.replace('num_warps=16','num_warps=8',1) == original
    return changed


def create(torch,*,enabled=False):
    assert enabled is True
    namespace = dict(vars(parent))
    exec(compile(source(),__file__+':local16warps','exec'),namespace)
    core = namespace['create'](torch,enabled=True)
    core.candidate_arithmetic += '; same local16x32/source/MMA/loop order with16warp launch; fullgradientbytes required'
    return core
