"""Direct, independently owned current VJPs with two FP32 dK/dV storage layouts.

The column output computes DS.T@Q rather than its transposed matrix equation.
BF16 inputs, FP32 prefix accumulation, final per-head BF16 cast and every
gradient product remain. No global custom-op registration occurs here.
"""
import builtins
import ctypes as C
import hashlib
import importlib.util
import inspect
import linecache
from pathlib import Path
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def accumulate_column(torch, output, left, right):
    # Column-major C[END,D] += DS.T[END,ROWS] @ Q[ROWS,D].
    from small_sft_score_attention import _cublas
    assert output.stride(1) == 1 and output.stride(2) >= output.shape[1]
    alpha, beta = C.c_float(1.), C.c_float(1.)
    status = _cublas(torch).cublasGemmStridedBatchedEx(
        torch.cuda.current_blas_handle(), 0, 1,
        left.shape[2], right.shape[2], left.shape[1],
        C.byref(alpha), left.data_ptr(), 14, left.stride(1), left.stride(0),
        right.data_ptr(), 14, right.stride(1), right.stride(0), C.byref(beta),
        output.data_ptr(), 0, output.stride(2), output.stride(0),
        left.shape[0], 68, 99)
    if status:
        raise RuntimeError(f'cuBLAS column-output FP32 accumulation failed: {status}')


def build(torch, *, column_output, aligned_output=False, pack_depth=32, arena=None, register=False):
    if type(column_output) is not bool or type(aligned_output) is not bool or aligned_output and not column_output:
        raise ValueError('Explicit row or column output layout required')
    if pack_depth not in (32,64):
        raise ValueError('Only the selected and one larger contraction are bounded here')
    if arena is not None and (column_output or aligned_output or pack_depth!=32):
        raise ValueError('Memory allocation must be isolated from geometry changes')
    operations = {}
    proxy = ModuleType('owned_direct_attention_torch')
    proxy.__dict__.update(vars(torch))
    library = ModuleType('owned_direct_attention_library')
    library.__dict__.update(vars(torch.library))

    def direct(name, function, **kwargs):
        if name in operations:
            raise RuntimeError('Duplicate operation in owned direct provider')
        operations[name] = function
        return torch.library.custom_op(name, function, **kwargs) if register else function
    library.custom_op = direct
    proxy.library = library
    schedule = load(HERE/'small_sft_attention_schedule.py', 'gradient_layout_schedule')
    sparse = load(HERE/'small_sft_sparse_score.py', 'gradient_layout_sparse')
    original = schedule.from_source

    def selected(path, name, source):
        module = original(path, name, source)
        if path.name == 'small_sft50_cached_scheduled_attention.py':
            original_load = module.load

            def compile_owned(text, filename, mode, *args, **kwargs):
                if arena is not None and filename.endswith(':score'):
                    edits = [
                        ('scratch=torch.empty((2,group_heads,2048,length),device=query.device,dtype=torch.bfloat16)',
                         "scratch=_compressible_arena.get(torch,'scratch',(2,group_heads,2048,length),torch.bfloat16)"),
                        ('dk=torch.zeros_like(k,dtype=torch.float32,memory_format=torch.contiguous_format)',
                         "dk=_compressible_arena.get(torch,'dk',(group_heads,length,512),torch.float32,zero=True)"),
                        ('dv=torch.zeros_like(dk)',
                         "dv=_compressible_arena.get(torch,'dv',(group_heads,length,512),torch.float32,zero=True)"),
                    ]
                    for before, after in edits:
                        if text.count(before)!=1:
                            raise ValueError('Exact current scratch allocation required')
                        text = text.replace(before,after,1)
                if pack_depth == 64 and filename.endswith(':score'):
                    edits = [('local_lse.stride(1),64,64,32,num_warps=4,num_stages=2',
                              'local_lse.stride(1),64,64,64,num_warps=4,num_stages=2'),
                             ('local_lse.stride(1),64,128,32,num_warps=8,num_stages=2',
                              'local_lse.stride(1),64,128,64,num_warps=8,num_stages=2')]
                    if sum(text.count(a) for a,b in edits) != 1:
                        raise ValueError('Exact selected packing contraction required')
                    for before, after in edits:
                        text = text.replace(before, after, 1)
                linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
                return builtins.compile(text, filename, mode, *args, **kwargs)
            module.compile = compile_owned

            def score(path, name):
                result = original_load(path, name)
                if path.name == 'small_sft_score_attention.py':
                    result.SOURCE = sparse.rewrite(result.SOURCE)
                    result._compressible_arena = arena
                    if column_output:
                        source = inspect.getsource(result.create)
                        before = 'dk=torch.zeros_like(k,dtype=torch.float32,memory_format=torch.contiguous_format)'
                        after = 'dk=torch.zeros((group_heads,512,length),device=query.device,dtype=torch.float32).transpose(1,2)'
                        if aligned_output:
                            after = 'dk=torch.zeros((group_heads,512,((length+127)//128)*128),device=query.device,dtype=torch.float32).transpose(1,2)[:,:length]'
                        if source.count(before) != 1:
                            raise ValueError('Exact original gradient allocation required')
                        changed = source.replace(before, after, 1)
                        if changed.replace(after, before, 1) != source:
                            raise ValueError('Gradient allocation source inverse failed')
                        if aligned_output:
                            before_dv = 'dv=torch.zeros_like(dk)'
                            after_dv = after.replace('dk=', 'dv=', 1)
                            if changed.count(before_dv) != 1:
                                raise ValueError('Exact original value-gradient allocation required')
                            changed = changed.replace(before_dv, after_dv, 1)
                        key = __file__+':column_factory'
                        linecache.cache[key] = (len(changed), None, changed.splitlines(True), key)
                        result._accumulate = accumulate_column
                        scope = dict(vars(result))
                        exec(compile(changed, key, 'exec'), scope)
                        result.create = scope['create']
                return result
            module.load = score
        return module
    schedule.from_source = selected
    attention = schedule.create(proxy, enabled=True, tile=0)
    forward = operations['small_sft::global_stream_forward']
    backward = operations['small_sft::global_bmm_backward']
    vjp = backward.__globals__['_vjp']
    code = inspect.getsource(vjp)
    proof = dict(column_output=column_output, aligned_output=aligned_output, pack_depth=pack_depth,
                 compressible_memory=arena is not None, global_registration=register,
                 group_heads=inspect.getclosurevars(vjp).nonlocals['group_heads'],
                 VJP_source_sha256=hashlib.sha256(code.encode()).hexdigest(),
                 score_source_sha256=hashlib.sha256(vjp.__globals__['SOURCE'].encode()).hexdigest())
    return SimpleNamespace(forward=forward, backward=backward, vjp=vjp, attention=attention, proof=proof, source=code)
