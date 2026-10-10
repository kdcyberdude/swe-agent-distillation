"""Default-off local/global training core; frameworks are supplied after admission."""
from types import SimpleNamespace

def blocks(length, window, reverse=False):
    rows = [(start, min(start+1024,length), 0 if window is None else max(0,start-window+1))
        for start in range(0,length,1024)]
    return list(reversed(rows)) if reverse else rows

def allowed(query, key, length, window):
    return 0 <= key <= query < length and (window is None or key > query-window)

def valid_count(query, length, window):
    return sum(allowed(query,k,length,window) for k in range(length))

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
    def validate(q,k,v,go=None,window=None):
        if len(q.shape) != 4 or q.shape[0] != 1 or q.shape[1] != 32 or not 1225 <= q.shape[2] <= 1952:
            raise ValueError("Original B1/Q32/current batch-length range only")
        length,dim = q.shape[2:]
        kv,groups = (16,2) if window == 1024 and dim == 256 else (4,8) if window is None and dim == 512 else (0,0)
        if kv == 0 or k.shape != (1,kv,length,dim) or v.shape != k.shape:
            raise ValueError("Exact localD256/window1024 or globalD512/causal-only geometry")
        if any(x.dtype != torch.bfloat16 or x.device.type != "cuda" or x.device != q.device for x in (q,k,v)):
            raise ValueError("Original represented BF16 CUDA QKV only")
        if go is not None and (go.shape != (1,length,32,dim) or go.dtype != torch.bfloat16 or go.device != q.device):
            raise ValueError("Exact represented BF16 incoming gradient")
        if any(flags()[2:]):
            raise ValueError("TF32 and reduced-precision matmul reductions must be false")
        return length,dim,groups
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
    def probability(q,k,start,end,kstart,head,phase,groups,dim,window):
        length,nkeys = end-start,end-kstart
        groupq = q[:,head:head+groups,start:end].reshape(groups*length,dim)
        groupk = k[0,head//groups,kstart:end]
        logits = mm(groupq,groupk.transpose(0,1),phase).reshape(groups,length,nkeys)
        qi = torch.arange(start,end,device=q.device)[:,None]
        ki = torch.arange(kstart,end,device=q.device)[None,:]
        mask = ki <= qi
        if window is not None:
            mask = mask & (ki > qi-window)
        p = logits.masked_fill(~mask,-float("inf")).softmax(dim=-1)
        return p,groupq,groupk
    def forward(q,k,v,window):
        total,dim,groups = validate(q,k,v,window=window)
        y = torch.empty((1,total,32,dim),dtype=torch.bfloat16,device=q.device)
        for start,end,kstart in blocks(total,window):
            length,nkeys = end-start,end-kstart
            for head in range(0,32,groups):
                p,gq,gk = probability(q,k,start,end,kstart,head,"forward",groups,dim,window)
                gv = v[0,head//groups,kstart:end]
                part = dual(p.reshape(groups*length,nkeys),gv,"forward").reshape(groups,length,dim)
                y[:,start:end,head:head+groups].copy_(part.transpose(0,1).unsqueeze(0))
                del p,gq,gk,gv,part
        return y
    def vjp(q,k,v,go,window):
        # Approximate derivative of ideal attention with the candidate FP32 P.
        # Dual-product P_hat and BF16 returns round separately: this is not
        # exact differentiation of that rounded forward program.
        total,dim,groups = validate(q,k,v,go,window=window)
        dq = torch.zeros_like(q,dtype=torch.float32)
        dk = torch.zeros_like(k,dtype=torch.float32)
        dv = torch.zeros_like(v,dtype=torch.float32)
        # P is recomputed from the same candidate forward algorithm; no P is
        # retained across model layers, and no stock-internal P identity is claimed.
        for start,end,kstart in blocks(total,window,reverse=True):
            length,nkeys = end-start,end-kstart
            for head in reversed(range(0,32,groups)):
                p,gq,gk = probability(q,k,start,end,kstart,head,"backward",groups,dim,window)
                gv = v[0,head//groups,kstart:end]
                incoming = go[:,start:end,head:head+groups].transpose(1,2).reshape(groups*length,dim)
                dp = mm(incoming,gv.transpose(0,1),"backward").reshape(groups,length,nkeys)
                delta = (p*dp).sum(dim=-1,keepdim=True)
                ds = p*(dp-delta)
                # Absolute query0, one allowed key under this exact contract.
                # Do not zero whole key0 or any other small/nonzero gradient.
                if start == 0:
                    if valid_count(0,total,window) != 1:
                        raise ValueError("Proven one-valid-key contract")
                    ds[:,0,:] = 0
                    ledger["analytic_one_key_rows"] += groups
                qpart = dual(ds.reshape(groups*length,nkeys),gk,"backward")
                dq[:,head:head+groups,start:end].copy_(qpart.reshape(1,groups,length,dim))
                qheads,inheads = gq.reshape(groups,length,dim),incoming.reshape(groups,length,dim)
                groupk,groupv = None,None
                for h in range(groups):
                    pk = dual(ds[h].transpose(0,1),qheads[h],"backward")
                    pv = dual(p[h].transpose(0,1),inheads[h],"backward")
                    if h == 0:
                        groupk,groupv = pk,pv
                    else:
                        groupk,groupv = groupk+pk,groupv+pv
                        ledger["KV_group_adds"] += 2
                dk[0,head//groups,kstart:end].add_(groupk)
                dv[0,head//groups,kstart:end].add_(groupv)
                ledger["outer_KV_adds"] += 2
                del p,gq,gk,gv,incoming,dp,delta,ds,qpart,qheads,inheads,groupk,groupv,pk,pv
        return dq.to(torch.bfloat16),dk.to(torch.bfloat16),dv.to(torch.bfloat16)
    return SimpleNamespace(forward=forward,vjp=vjp,validate=validate,ledger=ledger,flags=flags,
        common_forward_changed=True,training_integration_ready=False,replicas=1)
