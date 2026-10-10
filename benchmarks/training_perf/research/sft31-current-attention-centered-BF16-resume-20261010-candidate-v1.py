"""Default-off local operation only; frameworks are supplied after admission."""
from types import SimpleNamespace

def blocks(reverse=False):
    rows = [(0,1024,0),(1024,1924,1)]
    return list(reversed(rows)) if reverse else rows

def allowed(query, key):
    return 0 <= key <= query < 1924 and key > query-1024

def valid_count(query):
    return sum(allowed(query,k) for k in range(1924))

def create(torch, *, enabled=False):
    if not enabled:
        raise RuntimeError("Centered BF16 operation requires explicit admission")
    ledger = dict(forward_mm=0,backward_mm=0,FP32_output_mm=0,
        BF16_input_mm=0,analytic_one_key_rows=0,KV_group_adds=0,outer_KV_adds=0)
    def flags():
        return [torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]
    def validate(q,k,v,go=None):
        if q.shape != (1,32,1924,256) or k.shape != (1,16,1924,256) or v.shape != k.shape:
            raise ValueError("Exact retained local geometry only")
        if any(x.dtype != torch.bfloat16 or x.device.type != "cuda" or x.device != q.device for x in (q,k,v)):
            raise ValueError("Original represented BF16 CUDA QKV only")
        if go is not None and (go.shape != (1,1924,32,256) or go.dtype != torch.bfloat16 or go.device != q.device):
            raise ValueError("Exact represented BF16 incoming gradient")
        if any(flags()[2:]):
            raise ValueError("TF32 and reduced-precision matmul reductions must be false")
    def mm(a,b,phase):
        if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
            raise ValueError("Every tensor-core operand is represented BF16")
        y = torch.mm(a,b,out_dtype=torch.float32)
        if y.dtype != torch.float32:
            raise RuntimeError("Actual CUDA mm FP32 output")
        ledger[phase+"_mm"] += 1
        ledger["FP32_output_mm"] += 1
        ledger["BF16_input_mm"] += 1
        return y
    def dual(a,b,phase):
        # First operand FP32, second exactly represented BF16; two-term residual.
        if a.dtype != torch.float32:
            raise ValueError("Retain P/dS in FP32 before decomposition")
        high = a.to(torch.bfloat16)
        low = (a-high.float()).to(torch.bfloat16)
        return mm(high,b,phase)+mm(low,b,phase)
    def probability(q,k,start,end,kstart,head,phase):
        length,nkeys = end-start,end-kstart
        groupq = q[:,head:head+2,start:end].reshape(2*length,256)
        groupk = k[0,head//2,kstart:end]
        logits = mm(groupq,groupk.transpose(0,1),phase).reshape(2,length,nkeys)
        qi = torch.arange(start,end,device=q.device)[:,None]
        ki = torch.arange(kstart,end,device=q.device)[None,:]
        mask = (ki <= qi) & (ki > qi-1024)
        p = logits.masked_fill(~mask,-float("inf")).softmax(dim=-1)
        return p,groupq,groupk
    def forward(q,k,v):
        validate(q,k,v)
        y = torch.empty((1,1924,32,256),dtype=torch.bfloat16,device=q.device)
        for start,end,kstart in blocks():
            length,nkeys = end-start,end-kstart
            for head in range(0,32,2):
                p,gq,gk = probability(q,k,start,end,kstart,head,"forward")
                gv = v[0,head//2,kstart:end]
                part = dual(p.reshape(2*length,nkeys),gv,"forward").reshape(2,length,256)
                y[:,start:end,head:head+2].copy_(part.transpose(0,1).unsqueeze(0))
                del p,gq,gk,gv,part
        return y
    def vjp(q,k,v,go):
        # Approximate derivative of ideal attention with the candidate FP32 P.
        # Dual-product P_hat and BF16 returns round separately: this is not
        # exact differentiation of that rounded forward program.
        validate(q,k,v,go)
        dq = torch.zeros_like(q,dtype=torch.float32)
        dk = torch.zeros_like(k,dtype=torch.float32)
        dv = torch.zeros_like(v,dtype=torch.float32)
        # P is recomputed from the same candidate forward algorithm; no P is
        # retained across model layers, and no stock-internal P identity is claimed.
        for start,end,kstart in blocks(reverse=True):
            length,nkeys = end-start,end-kstart
            for head in reversed(range(0,32,2)):
                p,gq,gk = probability(q,k,start,end,kstart,head,"backward")
                gv = v[0,head//2,kstart:end]
                incoming = go[:,start:end,head:head+2].transpose(1,2).reshape(2*length,256)
                dp = mm(incoming,gv.transpose(0,1),"backward").reshape(2,length,nkeys)
                delta = (p*dp).sum(dim=-1,keepdim=True)
                ds = p*(dp-delta)
                # Absolute query0, one allowed key under this exact contract.
                # Do not zero whole key0 or any other small/nonzero gradient.
                if start == 0:
                    if valid_count(0) != 1:
                        raise ValueError("Proven one-valid-key contract")
                    ds[:,0,:] = 0
                    ledger["analytic_one_key_rows"] += 2
                qpart = dual(ds.reshape(2*length,nkeys),gk,"backward")
                dq[:,head:head+2,start:end].copy_(qpart.reshape(1,2,length,256))
                qheads,inheads = gq.reshape(2,length,256),incoming.reshape(2,length,256)
                groupk,groupv = None,None
                for h in range(2):
                    pk = dual(ds[h].transpose(0,1),qheads[h],"backward")
                    pv = dual(p[h].transpose(0,1),inheads[h],"backward")
                    if h == 0:
                        groupk,groupv = pk,pv
                    else:
                        groupk,groupv = groupk+pk,groupv+pv
                        ledger["KV_group_adds"] += 2
                dk[0,head//2,kstart:end].add_(groupk)
                dv[0,head//2,kstart:end].add_(groupv)
                ledger["outer_KV_adds"] += 2
                del p,gq,gk,gv,incoming,dp,delta,ds,qpart,qheads,inheads,groupk,groupv,pk,pv
        return dq.to(torch.bfloat16),dk.to(torch.bfloat16),dv.to(torch.bfloat16)
    return SimpleNamespace(forward=forward,vjp=vjp,ledger=ledger,flags=flags,
        common_forward_changed=True,training_integration_ready=False,replicas=1)
