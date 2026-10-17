"""Prepare one already-generated native materialized boundary, CPU AST only.

No Torch import, CUDA call, model execution or live callable installation.
The returned method must only be installed by a separately admitted diagnostic
before fresh CUDA graph capture and must pass the unchanged native335 gate.
"""
import ast,copy,hashlib
from dataclasses import dataclass
from types import MethodType
from typing import Callable

def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(node):return ast.dump(node,include_attributes=False)
@dataclass(frozen=True)
class Epoch:
    request_id:str
    cache_epoch:str
    phase:str
    physical_rows:int
    actual_tokens:int
    first_position:int
    last_position:int
    def validate(self):
        if not self.request_id or not self.cache_epoch or self.phase not in ('prefill','decode'):raise ValueError('Original request/cache epoch and phase required')
        if not 1<=self.actual_tokens<=self.physical_rows<=32768 or not 0<=self.first_position<=self.last_position<32768:raise ValueError('Actual/padded rows and native absolute positions required')
        if self.phase=='decode' and self.actual_tokens!=1:raise ValueError('B1 decode evidence requires one actual token, never infer from padded rows')
@dataclass(frozen=True)
class Target:
    source_sha256:str
    line:int
    kernel:str
    buffer:str
    argument:int
    width:int
    rows_symbol:str
    stream_symbol:str
    written_pointer:str

def prepare(source:str,target:Target):
    if sha(source.encode())!=target.source_sha256:raise ValueError('Original generated wrapper source changed')
    tree=ast.parse(source);runner=next((n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Runner'),None)
    if runner is None:raise ValueError('Actual native Runner wrapper required')
    original=next((n for n in runner.body if isinstance(n,ast.FunctionDef) and n.name=='call'),None)
    if original is None or [a.arg for a in original.args.args]!=['self','args']:raise ValueError('Exact native bound Runner.call(self,args) contract')
    assignments=[n for n in ast.walk(original) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==target.buffer for t in n.targets)]
    if len(assignments)!=1:raise ValueError('Materialized output buffer allocation must be unique')
    allocation=assignments[0].value
    if not isinstance(allocation,ast.Call) or not isinstance(allocation.func,ast.Name) or allocation.func.id!='empty_strided_cuda':raise ValueError('No observation of fused internal/register values or alias-only buffers')
    expected=[f'({target.rows_symbol}, {target.width})',f'({target.width}, 1)','torch.bfloat16']
    if [ast.unparse(a) for a in allocation.args]!=expected:raise ValueError('Exact existing contiguous native BF16 buffer required')
    # Prove selected kernel argument is a stored pointer in the unchanged
    # embedded native Triton source, rather than guessing from a buffer name.
    kernel_assign=next((n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==target.kernel for t in n.targets)),None)
    if kernel_assign is None or not isinstance(kernel_assign.value,ast.Call):raise ValueError('Pinned existing native kernel object required')
    embedded=next((x.value for x in kernel_assign.value.args if isinstance(x,ast.Constant) and isinstance(x.value,str) and 'def '+target.kernel+'(' in x.value),None)
    if embedded is None:raise ValueError('Original native compiled kernel source missing')
    kernel=next(n for n in ast.parse(embedded).body if isinstance(n,ast.FunctionDef) and n.name==target.kernel)
    if kernel.args.args[target.argument].arg!=target.written_pointer:raise ValueError('Original pointer argument identity differs')
    stores=[n for n in ast.walk(kernel) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='store']
    if not any(any(isinstance(v,ast.Name) and v.id==target.written_pointer for v in ast.walk(n.args[0])) for n in stores):raise ValueError('Target pointer is not materialized by original native store')
    method=copy.deepcopy(original);found=[]
    class Insert(ast.NodeTransformer):
        def visit_Expr(self,node):
            if node.lineno!=target.line:return node
            call=node.value
            if not isinstance(call,ast.Call) or ast.unparse(call.func)!=target.kernel+'.run' or ast.unparse(call.args[target.argument])!=target.buffer:raise ValueError('Exact already-generated native launch binding differs')
            stream=next((v.value for v in call.keywords if v.arg=='stream'),None)
            if not isinstance(stream,ast.Name) or stream.id!=target.stream_symbol:raise ValueError('Original explicit native stream required')
            found.append(node);observe=ast.Expr(value=ast.Call(func=ast.Name(id='__passive_boundary_copy__',ctx=ast.Load()),args=[ast.Constant(value=f'{target.source_sha256}:{target.line}:{target.kernel}:{target.argument}'),ast.Name(id=target.buffer,ctx=ast.Load()),copy.deepcopy(stream),ast.Name(id=target.rows_symbol,ctx=ast.Load())],keywords=[]))
            return [node,ast.copy_location(observe,node)]
    method=Insert().visit(method)
    if len(found)!=1:raise ValueError('Exactly one concrete materialized native launch required')
    # Reject unknown stream changes instead of pretending same-stream ordering.
    for n in ast.walk(original):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('stream','set_stream'):raise ValueError('Multi-stream wrapper needs explicit writer/dependency lifetime audit')
        if isinstance(n,ast.Call):
            for kw in n.keywords:
                if kw.arg=='stream' and ast.unparse(kw.value)!=target.stream_symbol:raise ValueError('Other native streams require explicit copy-to-next-writer edges')
    stripped=copy.deepcopy(method)
    class Remove(ast.NodeTransformer):
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='__passive_boundary_copy__':return None
            return node
    stripped=Remove().visit(stripped)
    if canonical(stripped)!=canonical(original):raise ValueError('Original wrapper math/control statements changed')
    module=ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[]))
    return module,dict(original_source_sha256=target.source_sha256,original_method_AST_sha256=sha(canonical(original).encode()),original_kernel_source_sha256=sha(embedded.encode()),original_launch_AST_sha256=sha(canonical(found[0]).encode()),original_statements_bytecode_input_AST_unchanged=True,copy_inserted_after_native_launch_before_del_reuse=True,materialized_dtype='BF16',shape=[target.rows_symbol,target.width],stream=target.stream_symbol,status='CPU_PREPARED_NOT_INSTALLED_NOT_NATIVE335_QUALIFIED')

def bind_prepared(module,original_bound_method,enqueue_copy:Callable,filename:str):
    """Return an isolated method; do not mutate native module/Runner/globals.

    Primary must independently bind actual loaded callable/kernel identities,
    owned preallocated destination, live request/epoch and same-stream lifetime.
    This only compiles a FunctionDef as Python bytecode, never a module body.
    """
    function=original_bound_method.__func__;private=dict(function.__globals__);private['__passive_boundary_copy__']=enqueue_copy
    exec(compile(module,filename,'exec'),private)
    return MethodType(private['call'],original_bound_method.__self__)
