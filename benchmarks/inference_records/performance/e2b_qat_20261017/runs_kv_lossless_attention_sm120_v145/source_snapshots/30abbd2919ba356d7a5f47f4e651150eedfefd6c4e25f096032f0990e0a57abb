"""Derive pinned native attention, changing only exact K/V loads and wiring."""
import ast
import copy
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys

NATIVE_SHA='65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'


def transform(source):
    if hashlib.sha256(source.encode()).hexdigest()!=NATIVE_SHA:
        raise ValueError('Native attention source changed')
    original=ast.parse(source);tree=copy.deepcopy(original)
    kernel=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='kernel_unified_attention')
    host=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='unified_attention')
    saved=[]
    for label,ptr,offset,meta in [('K_load','key_cache_ptr','k_offset','K_meta'),('V_load','value_cache_ptr','v_offset','V_meta')]:
        nodes=[n for n in ast.walk(kernel) if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id==label and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='tl.load']
        if len(nodes)!=1:raise ValueError('Native KV load assignment changed')
        node=nodes[0];old=node.value
        if (not isinstance(old,ast.Call) or ast.unparse(old.func)!='tl.load' or
                ast.unparse(old.args[0])!=ptr+' + '+offset or
                {x.arg for x in old.keywords}!={'mask','other'}):
            raise ValueError('Native KV pointer/mask load changed')
        mask=next(x.value for x in old.keywords if x.arg=='mask')
        saved.append((node,old))
        node.value=ast.parse(f'lossless_load_bits({ptr}.to(tl.pointer_type(tl.uint16)), {meta}, {offset}, {ast.unparse(mask)}).to(tl.bfloat16, bitcast=True)',mode='eval').body
    launches=[n for n in ast.walk(host) if isinstance(n,ast.Call) and isinstance(n.func,ast.Subscript) and isinstance(n.func.value,ast.Name) and n.func.value.id==kernel.name]
    if len(launches)!=1:raise ValueError('Native kernel dispatch changed')
    for name in ['K_meta','V_meta']:
        kernel.args.args.append(ast.arg(arg=name));kernel.args.defaults.append(ast.Constant(None))
        host.args.kwonlyargs.append(ast.arg(arg=name));host.args.kw_defaults.append(None)
        launches[0].keywords.append(ast.keyword(arg=name,value=ast.Name(id=name,ctx=ast.Load())))
    imported=ast.parse('from inference_adk_qat_kv_lossless_kernels import load_bits as lossless_load_bits').body[0]
    tree.body.append(imported)
    derived=ast.unparse(ast.fix_missing_locations(tree))
    # Removing only the declared load replacements, pointer parameters and
    # wiring must recover the complete original arithmetic/control AST.
    for node,old in saved:node.value=old
    del kernel.args.args[-2:];del kernel.args.defaults[-2:]
    del host.args.kwonlyargs[-2:];del host.args.kw_defaults[-2:]
    del launches[0].keywords[-2:];tree.body.pop()
    if ast.dump(tree,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Undeclared native attention transformation')
    license_lines='\n'.join(line for line in source.splitlines()[:4] if line.startswith('# SPDX'))
    return license_lines+'\n'+derived+'\n'


def build(native,output):
    source=Path(inspect.getsourcefile(native)).read_text()
    path=output/'generated_lossless_attention.py';path.write_text(transform(source))
    spec=importlib.util.spec_from_file_location('qat_lossless_attention_generated',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    def call(*,K_meta,V_meta,**kwargs):
        import torch
        k,v=kwargs['k'],kwargs['v']
        if (kwargs.get('use_td',False) or kwargs.get('kv_quant_mode',0)!=0 or
                k.dtype!=torch.bfloat16 or v.dtype!=torch.bfloat16 or
                k.shape!=v.shape or tuple(k.shape[1:])!=(16,1,512) or
                not k.is_contiguous() or not v.is_contiguous() or
                K_meta.dtype!=torch.uint8 or V_meta.dtype!=torch.uint8 or
                K_meta.numel()!=k.numel()//64 or V_meta.numel()!=v.numel()//64):
            raise ValueError('Require BF16 contiguous global512/oneKV/page16, raw quant mode and exact block metadata')
        return module.unified_attention(K_meta=K_meta,V_meta=V_meta,**kwargs)
    return call
