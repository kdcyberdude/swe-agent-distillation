"""Split independent value columns; retain native2D score/softmax reductions."""
import ast
import copy
import inspect
import json
from pathlib import Path
from types import FunctionType

from inference_adk_qat_prefill_reuse import host_source


def kernel_tree(source,parts):
    if type(parts) is not int or parts not in (2,4):raise ValueError('Require predeclared2/4value parts')
    original=ast.parse(source);tree=copy.deepcopy(original);function=tree.body[0]
    assert isinstance(function,ast.FunctionDef) and function.name=='kernel_unified_attention'
    changes=[]
    def change(node,field,value):
        changes.append((node,field,getattr(node,field)));setattr(node,field,value)
    class Rename(ast.NodeTransformer):
        def __init__(self,before,after):self.before,self.after=before,after
        def visit_Name(self,node):
            return ast.copy_location(ast.Name(id=self.after,ctx=node.ctx),node) if node.id==self.before else node
    def renamed(value,before,after):return Rename(before,after).visit(copy.deepcopy(value))
    assignments=[n for n in ast.walk(function) if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)]
    def one(name,predicate=lambda n:True):
        found=[n for n in assignments if n.targets[0].id==name and predicate(n)]
        assert len(found)==1,name
        return found[0]
    change(function,'name',f'kernel_value_columns_{parts}')
    acc=one('acc',lambda n:isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='tl.zeros')
    change(acc,'value',renamed(acc.value,'HEAD_SIZE_PADDED','VALUE_WIDTH'))
    for name in ('v_offset','output_offset'):
        node=one(name);change(node,'value',renamed(node.value,'offs_d','offs_v'))
    load=one('V_load',lambda n:isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='tl.load')
    change(load,'value',renamed(load.value,'dim_mask','value_dim_mask'))
    stores=[n for n in ast.walk(function) if isinstance(n,ast.Call) and ast.unparse(n.func)=='tl.store'
        and ast.unparse(n.args[0])=='output_ptr + output_offset']
    assert len(stores)==1
    mask,=[k for k in stores[0].keywords if k.arg=='mask']
    change(mask,'value',renamed(mask.value,'dim_mask','value_dim_mask'))
    offset=one('offs_d');index=function.body.index(offset)+1
    definitions=ast.parse(f'''VALUE_WIDTH: tl.constexpr = HEAD_SIZE_PADDED // {parts}
offs_v = tl.program_id(2) * VALUE_WIDTH + tl.arange(0, VALUE_WIDTH)
value_dim_mask = tl.where(offs_v < HEAD_SIZE, 1, 0).to(tl.int1)
''').body
    function.body[index:index]=definitions
    guard=ast.parse('tl.static_assert(not IS_3D and not USE_TD and not USE_TD_QO and HEAD_SIZE == 512 and HEAD_SIZE_PADDED == 512 and KV_QUANT_MODE == 0 and not USE_FP8 and not Q_IS_FP8)').body[0]
    function.body.insert(0,guard)
    candidate=copy.deepcopy(ast.fix_missing_locations(tree))
    function.body.remove(guard)
    for node in definitions:function.body.remove(node)
    for node,field,value in reversed(changes):setattr(node,field,value)
    assert ast.dump(tree,include_attributes=False)==ast.dump(original,include_attributes=False)
    return candidate


def clone_kernel(native,source,parts):
    from triton.runtime.jit import JITFunction
    assert ast.dump(ast.parse(native.src),include_attributes=False)==ast.dump(ast.parse(source),include_attributes=False)
    tree=kernel_tree(source,parts);name=tree.body[0].name
    function=FunctionType(native.fn.__code__,native.fn.__globals__.copy(),name,native.fn.__defaults__,native.fn.__closure__)
    function.__qualname__=name;function.__module__=__name__
    function.__kwdefaults__=copy.copy(native.fn.__kwdefaults__)
    function.__annotations__=native.fn.__annotations__.copy()
    candidate=JITFunction(function,version=native.version,do_not_specialize=native.do_not_specialize,
        do_not_specialize_on_alignment=native.do_not_specialize_on_alignment,
        debug=native.debug,noinline=native.noinline,repr=native._repr,launch_metadata=native.launch_metadata)
    assert candidate.hash is None
    candidate._unsafe_update_src(ast.unparse(tree))
    globals()[name]=candidate
    return candidate


class ColumnRouter:
    def __init__(self,native,candidate,parts,dtype):
        self.native,self.candidate,self.parts,self.dtype=native,candidate,parts,dtype
        self.selected,self.fallback=0,0
        self.compiled={}

    def remember(self,result,route):
        if not hasattr(result,'metadata'):return result
        entry=dict(route=route,name=result.name,n_regs=result.n_regs,n_spills=result.n_spills,
            shared=getattr(result.metadata,'shared',None),num_warps=getattr(result.metadata,'num_warps',None),
            num_stages=getattr(result.metadata,'num_stages',None))
        self.compiled[json.dumps(entry,sort_keys=True)]=entry
        return result

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            q,k,v=(kwargs.get(name) for name in ('query_ptr','key_cache_ptr','value_cache_ptr'))
            selected=(not args and isinstance(grid,tuple) and len(grid)==2 and grid[1]==4
                and q is not None and tuple(q.shape)==(5,32,512)
                and all(x is not None and x.dtype==self.dtype for x in (q,k,v))
                and kwargs.get('num_seqs')==1 and kwargs.get('num_query_heads')==32
                and kwargs.get('num_queries_per_kv')==8 and kwargs.get('BLOCK_M')==16 and kwargs.get('BLOCK_Q')==2
                and kwargs.get('HEAD_SIZE')==kwargs.get('HEAD_SIZE_PADDED')==512
                and kwargs.get('SLIDING_WINDOW')==0 and kwargs.get('KV_QUANT_MODE')==0
                and kwargs.get('IS_3D') is False and kwargs.get('USE_TD') is False
                and kwargs.get('USE_TD_QO') is False and kwargs.get('USE_FP8') is False
                and kwargs.get('Q_IS_FP8') is False)
            if selected:
                self.selected+=1
                return self.remember(self.candidate[grid+(self.parts,)](*args,**kwargs),'columns')
            self.fallback+=1
            return self.remember(self.native[grid](*args,**kwargs),'fallback')
        return launch


def build(native,parts):
    source=Path(inspect.getsourcefile(native)).read_text();host_source(source)
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='kernel_unified_attention')
    kernel=native.__globals__['kernel_unified_attention']
    candidate=clone_kernel(kernel,ast.get_source_segment(source,node),parts)
    router=ColumnRouter(kernel,candidate,parts,native.__globals__['torch'].bfloat16)
    namespace=native.__globals__.copy();namespace['kernel_unified_attention']=router
    function=FunctionType(native.__code__,namespace,native.__name__,native.__defaults__,native.__closure__)
    function.__kwdefaults__=copy.copy(native.__kwdefaults__)
    function.__annotations__=native.__annotations__.copy()
    function.value_columns_router=router
    return function
