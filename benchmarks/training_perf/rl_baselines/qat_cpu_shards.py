"""Offload FSDP shards while retaining native single-tensor CUDA AdamW."""
from types import SimpleNamespace


def initialize(torch,factory,policy,base):
    import torch.distributed.fsdp as fsdp
    import torch.distributed.tensor as tensor
    shard,distribute=fsdp.fully_shard,tensor.distribute_tensor
    def fully_shard(*args,**kwargs):
        return shard(*args,**kwargs,offload_policy=fsdp.CPUOffloadPolicy(pin_memory=False))
    def distribute_tensor(*args,**kwargs):
        return distribute(*args,**kwargs).cpu()
    fsdp.fully_shard=fully_shard
    tensor.distribute_tensor=distribute_tensor
    try:
        return factory.init_policy(policy,base)
    finally:
        fsdp.fully_shard=shard
        tensor.distribute_tensor=distribute


def local(value):
    return value.to_local() if hasattr(value,'to_local') else value


class GPUAdamW:
    def __init__(self,torch,parameters,device='cuda'):
        self.torch,self.parameters,self.device=torch,parameters,device
        self.mirrors=[torch.nn.Parameter(local(p).detach().to(device).clone()) for p in parameters]
        # DTensor parameters use the native single-tensor path by default.
        self.optimizer=torch.optim.AdamW(self.mirrors,lr=1e-5,foreach=False)

    def zero_grad(self,set_to_none=True):
        for p in self.parameters:p.grad=None
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        proxies=[SimpleNamespace(grad=p.grad.to(self.device)) for p in self.parameters]
        self.torch.nn.utils.clip_grad_norm_(proxies,1.)
        with self.torch.no_grad():
            for mirror,p,proxy in zip(self.mirrors,self.parameters,proxies,strict=True):
                mirror.copy_(local(p))
                mirror.grad=local(proxy.grad)
        self.optimizer.step()
        with self.torch.no_grad():
            for mirror,p in zip(self.mirrors,self.parameters,strict=True):
                local(p).copy_(mirror)

    def state_dict(self):
        return self.optimizer.state_dict()


def qualify(torch,device):
    # Represented nonzero BF16 factors and gradients exercise clipping and
    # several Adam moments. The CUDA control and FP64 reference share inputs.
    values=[torch.randn(32,64,dtype=torch.bfloat16)*.1,torch.zeros(64,32,dtype=torch.bfloat16)]
    cpu=[torch.nn.Parameter(v.clone()) for v in values]
    native=[torch.nn.Parameter(v.to(device)) for v in values]
    reference=[torch.nn.Parameter(v.double().to(device)) for v in values]
    candidate=GPUAdamW(torch,cpu,device)
    control=torch.optim.AdamW(native,lr=1e-5,foreach=False)
    ideal=torch.optim.AdamW(reference,lr=1e-5,foreach=False)
    rows=[]
    for step in range(3):
        gradients=[torch.randn_like(v)*(.01 if step==0 else .001) for v in values]
        for target,gradient in zip(cpu,gradients,strict=True):target.grad=gradient.clone()
        for target,gradient in zip(native,gradients,strict=True):target.grad=gradient.to(device)
        for target,gradient in zip(reference,gradients,strict=True):target.grad=gradient.double().to(device)
        candidate.step()
        torch.nn.utils.clip_grad_norm_(native,1.);control.step()
        torch.nn.utils.clip_grad_norm_(reference,1.);ideal.step()
        for c,n,r in zip(cpu,native,reference,strict=True):
            exact=torch.equal(c.detach(),n.detach().cpu())
            relative=float(((c.double().to(device)-r).norm()/r.norm()).detach())
            rows.append(dict(step=step+1,native_CUDA_parameter_bytes_exact=exact,
                relative_l2_against_FP64=relative,limit=.02,passed=exact and relative<=.02))
    if not all(r['passed'] for r in rows):raise ValueError('GPU mirrored AdamW gate failed: '+str(rows))
    return rows
