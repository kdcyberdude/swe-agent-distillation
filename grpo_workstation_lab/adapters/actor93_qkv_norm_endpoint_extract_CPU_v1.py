"""Passive source extraction: original reductions and pre-RoPE dependency slices."""
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
CACHE=LAB/'experiments/QATSERVICEV93/cache/vllm/torch_compile_cache/torch_aot_compile/92ef8e480fcb140d910c7ae71cad377fc6a84d0c44384bc557d084385256d0f8/inductor_cache'
SOURCES={256:CACHE/'b4/cb4tj7gyp676lq6d2trgyovdtqo4lzng6blc53zitk3664trn2pi.py',512:CACHE/'7q/c7q473iefuy2ltxxzkmv2zpx6bs62v5ubv2lje44dfcdahqnd5at.py'}

def cached_function(path,name):
    matches=[]
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='triton' and node.targets[0].id==name:
            text=node.value.args[1].value
            function=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
            matches.append(function)
    if not matches or any(ast.dump(fn,include_attributes=False)!=ast.dump(matches[0],include_attributes=False) for fn in matches):raise RuntimeError('Static/live source mismatch '+name)
    return matches[0]

def weighted_slice(function):
    result=copy.deepcopy(function)
    stores={'out_ptr0':'tmp14','out_ptr1':'tmp37','out_ptr2':'tmp76','out_ptr3':'tmp99'}
    def body_slice(body):
        terminal=[]
        for node in body:
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='store':
                changed=copy.deepcopy(node)
                pointer=next(n.id for n in ast.walk(changed.value.args[0]) if isinstance(n,ast.Name) and n.id in stores)
                changed.value.args[1]=ast.Name(id=stores[pointer],ctx=ast.Load());terminal.append(changed)
        needed={n.id for node in terminal for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
        retained=[]
        for node in reversed(body):
            if isinstance(node,ast.Assign):
                targets={n.id for target in node.targets for n in ast.walk(target) if isinstance(n,ast.Name)}
                if targets & needed:
                    retained.append(copy.deepcopy(node));needed-=targets
                    needed|={n.id for n in ast.walk(node.value) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
        return list(reversed(retained))+terminal
    branch=next(n for n in result.body if isinstance(n,ast.If))
    branch.body=body_slice(branch.body)
    if len(branch.orelse)!=1 or not isinstance(branch.orelse[0],ast.If):raise RuntimeError('Expected original two Q/K branches')
    branch.orelse[0].body=body_slice(branch.orelse[0].body)
    ast.fix_missing_locations(result)
    return result

def extracted_functions():
    out=[];proof=[]
    for dim,path in SOURCES.items():
        redname='triton_red_fused_1' if dim==256 else 'triton_red_fused_3'
        pointname='triton_poi_fused_2' if dim==256 else 'triton_poi_fused_4'
        red=cached_function(path,redname);point=cached_function(path,pointname)
        slice_=weighted_slice(point)
        redout=copy.deepcopy(red);redout.name=f'actor93_sum_v_{dim}';redout.decorator_list=[ast.Attribute(value=ast.Name(id='triton',ctx=ast.Load()),attr='jit',ctx=ast.Load())]
        slice_.name=f'actor93_weighted_qk_{dim}';slice_.decorator_list=copy.deepcopy(redout.decorator_list)
        ast.fix_missing_locations(redout);ast.fix_missing_locations(slice_)
        out.extend([redout,slice_]);proof.append({'width':dim,'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'reduction_function':redname,'pointwise_function':pointname,'reduction_body_AST_sha256':hashlib.sha256(ast.dump(ast.Module(body=red.body,type_ignores=[]),include_attributes=False).encode()).hexdigest(),'pre_RoPE_stores':{'out_ptr0':'tmp14','out_ptr1':'tmp37','out_ptr2':'tmp76','out_ptr3':'tmp99'},'pointwise_slice_AST_sha256':hashlib.sha256(ast.dump(ast.Module(body=slice_.body,type_ignores=[]),include_attributes=False).encode()).hexdigest()})
    return out,proof

if __name__=='__main__':
    functions,proof=extracted_functions()
    path=LAB/'adapters/actor93_qkv_norm_endpoint_kernels_v1.py'
    with path.open('x') as stream:stream.write('"""Literal actual93 reductions and pre-RoPE weighted endpoint slices; GPU import only."""\nimport triton\nimport triton.language as tl\nfrom torch._inductor.runtime.triton_helpers import libdevice\n\n'+ '\n\n'.join(ast.unparse(fn) for fn in functions)+'\n')
    report=LAB/'reports/actor93_qkv_norm_endpoint_AST_source_proof_v1.json'
    with report.open('x') as stream:json.dump({'kind':'actor93_qkv_norm_endpoint_AST_source_proof_v1','scope':'Exact original reductions; weighted pointwise backwards dependency slices before rotary; no scalar arithmetic or cast changed. Packed pointer layout and masks retained; unused RoPE/position assignments removed. Generic contiguous ABI relocation requires actual GPU audit, not policy admission.','functions':proof,'CUDA_initialized':False},stream,sort_keys=True,indent=2);stream.write('\n')
    print(path,report)
