"""Default-off unoptimized three-plane E2B tiled attention arithmetic fork."""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = HERE / 'sft31-current-attention-centered-BF16-training-resume-20261010-candidate-v1.py'
BASE_SHA = 'e4d17b7ad1c99ada847261a1f9090305df59e3ff4e3eae123571d0f998039431'
GEOMETRY = HERE / 'e2b-sft-32k-context-resume-20261011-attention-candidate-v1.py'
GEOMETRY_SHA = '2fff9f0f63089bcb28a40ace894f55d1e568450112f2c2f65dd84c7a220b9ad9'


def require(ok, message):
    if not ok: raise ValueError(message)


def arithmetic_seams(base):
    tree = ast.parse(base)
    create = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'create')
    dual = next(n for n in create.body if isinstance(n, ast.FunctionDef) and n.name == 'dual')
    old = '    ' + ast.get_source_segment(base, dual) + '\n'
    new = '''    pack_ledger = dict(forward_pack_calls=0,backward_pack_calls=0,planes=3)
    def pack(a,phase):
        if a.dtype != torch.float32:
            raise ValueError("Retain P/dS in FP32 before decomposition")
        high = a.to(torch.bfloat16)
        residual = a-high.float()
        low = residual.to(torch.bfloat16)
        third = (residual-low.float()).to(torch.bfloat16)
        pack_ledger[phase+"_pack_calls"] += 1
        return high,low,third
    def product(high,low,third,b,phase):
        return (mm(high,b,phase)+mm(low,b,phase))+mm(third,b,phase)
    def dual(a,b,phase):
        high,low,third = pack(a,phase)
        return product(high,low,third,b,phase)
'''
    return [(old,new),
        ('# Dual-product P_hat and BF16 returns round separately:',
         '# Three-plane-product P_hat and BF16 returns round separately:'),
        ('                qpart = dual(ds.reshape(groups*length,nkeys),gk,"backward")',
         '                ds_high,ds_low,ds_third = pack(ds,"backward")\n                qpart = product(ds_high.reshape(groups*length,nkeys),ds_low.reshape(groups*length,nkeys),ds_third.reshape(groups*length,nkeys),gk,"backward")'),
        ('                groupk,groupv = None,None',
         '                p_high,p_low,p_third = pack(p,"backward")\n                groupk,groupv = None,None'),
        ('                    pk = dual(ds[h].transpose(0,1),qheads[h],"backward")',
         '                    pk = product(ds_high[h].transpose(0,1),ds_low[h].transpose(0,1),ds_third[h].transpose(0,1),qheads[h],"backward")'),
        ('                    pv = dual(p[h].transpose(0,1),inheads[h],"backward")',
         '                    pv = product(p_high[h].transpose(0,1),p_low[h].transpose(0,1),p_third[h].transpose(0,1),inheads[h],"backward")'),
        ('                del p,gq,gk,gv,incoming,dp,delta,ds,qpart,qheads,inheads,groupk,groupv,pk,pv',
         '                del p,gq,gk,gv,incoming,dp,delta,ds,qpart,qheads,inheads,groupk,groupv,pk,pv,ds_high,ds_low,ds_third,p_high,p_low,p_third'),
        ('validate=validate,ledger=ledger,flags=flags,',
         'validate=validate,ledger=ledger,flags=flags,packing_ledger=pack_ledger,planes=3,')]


def transform(source, seams, inverse=False):
    for before,after in reversed(seams) if inverse else seams:
        old,new = (after,before) if inverse else (before,after)
        require(source.count(old) == 1, 'One exact three-plane/geometry seam: '+old)
        source = source.replace(old,new,1)
    return source


def render(*, variable_tokens=False):
    base = BASE.read_text()
    require(hashlib.sha256(base.encode()).hexdigest() == BASE_SHA, 'Frozen unoptimized centered base')
    require(hashlib.sha256(GEOMETRY.read_bytes()).hexdigest() == GEOMETRY_SHA, 'Frozen E2B geometry provider')
    spec = importlib.util.spec_from_file_location('geometry_only',GEOMETRY)
    geometry = importlib.util.module_from_spec(spec);spec.loader.exec_module(geometry)
    seams = geometry.core_seams() + arithmetic_seams(base)
    source = transform(base,seams)
    if variable_tokens:
        variable = [('q.shape[2] != 32768','not 2 <= q.shape[2] <= 32768'),
                    ('Exact E2B B1/Q8/T32768 operation only','E2B B1/Q8/T2..32768 operation only')]
        rendered = transform(source,variable)
        require(transform(rendered,variable,inverse=True) == source,'Variable-T geometry inverse')
        source = rendered
        seams += variable
    require(transform(source,seams,inverse=True) == base,'Whole frozen-base source inverse')
    ast.parse(source)
    return source


def create(torch, *, variable_tokens=False, enabled=False):
    require(enabled is True,'Three-plane candidate is default off; root admission required')
    module = ModuleType('private_unoptimized_E2B_three_plane')
    exec(compile(render(variable_tokens=variable_tokens),__file__+':rendered','exec'),module.__dict__)
    return module.create(torch,enabled=True)


def create_variable(torch, *, enabled=False):
    """Separately selected T2..32768 GRPO geometry; no training qualification."""
    return create(torch,variable_tokens=True,enabled=enabled)


if __name__ == '__main__':
    print('{"default_off":true,"planes":3,"GPU_calls":0,"numerical_qualified":false}')
