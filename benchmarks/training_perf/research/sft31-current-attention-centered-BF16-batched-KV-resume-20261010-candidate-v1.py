"""Default-off exact batched-KV source seam over frozen centered-BF16 cores."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ANCESTORS = {
    "local": ("sft31-current-attention-centered-BF16-resume-20261010-candidate-v1.py",
        "f72d4a29b4ef44c242e489b480a03e33b41d4a035b2fefe1b4fa296426f29e7a", 2),
    "global": ("sft31-current-attention-centered-BF16-global-resume-20261010-candidate-v1.py",
        "66c6a508fc2287390a1063c6da097b294feb8003294fafa560c73b7d90639dfa", 8),
}
HELPER = """    def bmm(a,b,phase):
        if (a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16
            or len(a.shape) != 3 or len(b.shape) != 3
            or a.shape[0] != {g} or b.shape[0] != {g}
            or a.shape[2] != b.shape[1]):
            raise ValueError("Exact GQA-head BF16 batched product operands")
        y = torch.bmm(a,b,out_dtype=torch.float32)
        if y.dtype != torch.float32 or tuple(y.shape) != (a.shape[0],a.shape[1],b.shape[2]):
            raise RuntimeError("Actual GQA-head CUDA bmm FP32 output geometry")
        ledger[phase+"_bmm"] += 1
        ledger["FP32_output_bmm"] += 1
        ledger["BF16_input_bmm"] += 1
        return y
    def dual_bmm(a,b,phase):
        if a.dtype != torch.float32:
            raise ValueError("Retain batched P/dS in FP32 before decomposition")
        high = a.to(torch.bfloat16)
        low = (a-high.float()).to(torch.bfloat16)
        return bmm(high,b,phase)+bmm(low,b,phase)
"""
BEFORE = """                groupk,groupv = None,None
                for h in range({g}):
                    pk = dual(ds[h].transpose(0,1),qheads[h],"backward")
                    pv = dual(p[h].transpose(0,1),inheads[h],"backward")
                    if h == 0:
                        groupk,groupv = pk,pv
                    else:
                        groupk,groupv = groupk+pk,groupv+pv
                        ledger["KV_group_adds"] += 2
"""
AFTER = """                # Keep each head's FP32 product separate; do not contract heads.
                groupks = dual_bmm(ds.transpose(1,2),qheads,"backward")
                groupvs = dual_bmm(p.transpose(1,2),inheads,"backward")
                groupk,groupv = groupks[0],groupvs[0]
                for h in range(1,{g}):
                    groupk,groupv = groupk+groupks[h],groupv+groupvs[h]
                    ledger["KV_group_adds"] += 2
"""

def render(scope):
    if scope not in ANCESTORS:
        raise ValueError("Exact retained local/global operation only")
    filename, digest, groups = ANCESTORS[scope]
    payload = (HERE / filename).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Frozen centered-BF16 source pin")
    source = payload.decode()
    seams = [
        ("BF16_input_mm=0,analytic_one_key_rows=0,KV_group_adds=0,outer_KV_adds=0)",
         "BF16_input_mm=0,analytic_one_key_rows=0,KV_group_adds=0,outer_KV_adds=0,\n"
         "        forward_bmm=0,backward_bmm=0,FP32_output_bmm=0,BF16_input_bmm=0)"),
        ("    def probability(q,k,start,end,kstart,head,phase):",
         HELPER.format(g=groups)+"    def probability(q,k,start,end,kstart,head,phase):"),
        (BEFORE.format(g=groups), AFTER.format(g=groups)),
        ("groupk,groupv,pk,pv\n", "groupk,groupv,groupks,groupvs\n"),
    ]
    changed = source
    for before, after in seams:
        if changed.count(before) != 1:
            raise ValueError("One exact batched-KV source seam")
        changed = changed.replace(before, after)
    inverse = changed
    for before, after in reversed(seams):
        if inverse.count(after) != 1:
            raise ValueError("One exact batched-KV inverse seam")
        inverse = inverse.replace(after, before)
    if inverse != source:
        raise ValueError("Whole batched-KV source inverse")
    return changed

def bind(scope):
    # Own compile namespace preserves every unchanged common-forward function.
    namespace = {"__file__": str(Path(__file__)), "__name__": "owned_batched_KV_"+scope}
    exec(compile(render(scope), str(Path(__file__))+":"+scope, "exec"), namespace)
    return SimpleNamespace(**namespace)

def create(torch, *, scope, enabled=False):
    if not enabled:
        raise RuntimeError("Batched-KV operation requires explicit admission")
    return bind(scope).create(torch, enabled=True)
