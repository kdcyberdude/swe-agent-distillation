"""Global16x32 VJP constrained to the measured99KiB shared-memory limit."""
import inspect

try:
    from . import large_sft_fused_global_vjp as parent
except ImportError:
    import large_sft_fused_global_vjp as parent

LENGTHS=parent.LENGTHS


def create(torch,*,enabled=False):
    if enabled is not True:raise ValueError('Explicit16x32 fused-global admission required')
    source=inspect.getsource(parent.create);assert source.count('num_warps=8')==1
    namespace={**vars(parent),'M':16,'N':32}
    exec(compile(source.replace('num_warps=8','num_warps=16',1),__file__+':mid','exec'),namespace)
    return namespace['create'](torch,enabled=True)
