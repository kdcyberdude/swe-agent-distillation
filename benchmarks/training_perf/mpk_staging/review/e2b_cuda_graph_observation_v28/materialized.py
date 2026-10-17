"""Exact generated launch-boundary copies; never synthesize fused intermediates."""
import ast,copy
from dataclasses import dataclass
from boundary import sha,canonical
@dataclass(frozen=True)
class Point:
    identity:str
    line:int
    launch:str
    buffer:str
    shape:tuple
    stride:tuple
    dtype:str
    when:str='after'

def prepare_points(source,expected_sha,points):
    if sha(source.encode())!=expected_sha:raise ValueError('Original native wrapper hash differs')
    tree=ast.parse(source);runner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Runner')
    original=next(n for n in runner.body if isinstance(n,ast.FunctionDef) and n.name=='call')
    if [a.arg for a in original.args.args]!=['self','args']:raise ValueError('Native Runner.call signature')
    selected={};seen=set()
    for p in points:
        if p.identity in seen or p.when not in ('before','after'):raise ValueError('Unique boundary identity/placement required')
        seen.add(p.identity)
        allocations=[n for n in ast.walk(original) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==p.buffer for t in n.targets)]
        if len(allocations)!=1:raise ValueError('Only uniquely allocated materialized buffer; aliases need separate audit')
        alloc=allocations[0].value
        if not isinstance(alloc,ast.Call) or ast.unparse(alloc.func)!='empty_strided_cuda':raise ValueError('Fused/register or alias target is unavailable')
        if [ast.unparse(a) for a in alloc.args]!=[str(p.shape).replace("'",''),str(p.stride).replace("'",''),p.dtype]:raise ValueError('Exact original allocation shape/stride/dtype required')
        calls=[n for n in ast.walk(original) if isinstance(n,ast.Expr) and n.lineno==p.line and isinstance(n.value,ast.Call)]
        if len(calls)!=1 or ast.unparse(calls[0].value)!=p.launch:raise ValueError('Actual original launch/arguments differ')
        call=calls[0].value
        if not any(isinstance(n,ast.Name) and n.id==p.buffer for n in ast.walk(call)):raise ValueError('Boundary not bound to actual native launch')
        if ast.unparse(call.func)=='extern_kernels.mm' and p.when=='after' and not any(k.arg=='out' and ast.unparse(k.value)==p.buffer for k in call.keywords):raise ValueError('MM output target differs')
        selected.setdefault(p.line,[]).append(p)
    class Insert(ast.NodeTransformer):
        def visit_Expr(self,n):
            if n.lineno not in selected:return n
            before=[];after=[]
            for p in selected[n.lineno]:
                # Raw stream binding is established before selected launches;
                # launch's native arguments remain bytecode-input AST identical.
                c=ast.Expr(value=ast.Call(func=ast.Name(id='__passive_boundary_copy__',ctx=ast.Load()),args=[ast.Constant(value=p.identity),ast.Name(id=p.buffer,ctx=ast.Load()),ast.Name(id='raw_stream0',ctx=ast.Load()),ast.Name(id='s72',ctx=ast.Load())],keywords=[]))
                (before if p.when=='before' else after).append(ast.copy_location(c,n))
            return before+[n]+after
    method=Insert().visit(copy.deepcopy(original))
    class Strip(ast.NodeTransformer):
        def visit_Expr(self,n):
            if isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='__passive_boundary_copy__':return None
            return n
    if canonical(Strip().visit(copy.deepcopy(method)))!=canonical(original):raise ValueError('Native computational/control AST changed')
    for n in ast.walk(original):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('set_stream','stream'):raise ValueError('Cross-stream ownership unproven')
    return ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),{'source_sha256':expected_sha,'original_method_AST_sha256':sha(canonical(original).encode()),'native_AST_unchanged_after_removing_observation_calls':True,'observations':len(points),'executed':False}
