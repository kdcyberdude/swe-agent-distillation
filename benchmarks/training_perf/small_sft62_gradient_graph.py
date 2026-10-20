"""Replay the same native validation kernels on fixed copies of current gradients."""
import hashlib
import json
from types import FunctionType

import small_sft62_gradient_batch as original


def checks(torch,values,names,trajectory,device):
    finite,active = [],[]
    norm = torch.zeros((),dtype=torch.float64,device=device)
    for index,g in enumerate(values):
        finite.append(torch.isfinite(g).all())
        if trajectory and 'lora_A' in names[index]:active.append(g.ne(0).any())
        norm += g.double().square().sum()
    return norm,torch.stack(finite+active)


def views(flat,values):
    offset,result = 0,[]
    for g in values:
        result.append(flat[offset:offset+g.numel()].view(g.shape));offset+=g.numel()
    if offset!=flat.numel():raise ValueError('Exact gradient storage layout required')
    return result


class Validation:
    def __init__(self):
        self.calls = self.audits = self.audited_gradients = 0
        self.passed = False
        self.flat = None

    def __call__(self,torch,parameters,names,trajectory,repetition,device):
        values = []
        for p in parameters:
            if p.grad is None:raise RuntimeError('Missing adapter gradient')
            values.append(p.grad.to_local() if hasattr(p.grad,'to_local') else p.grad)
        layout = [(tuple(g.shape),g.dtype,g.device) for g in values]
        if any(not g.is_contiguous() or g.dtype!=values[0].dtype or g.device!=values[0].device for g in values):
            raise ValueError('Original current contiguous homogeneous gradient layout required')
        if self.flat is None:
            self.layout,self.names,self.trajectory = layout,list(names),trajectory
            self.flat = torch.empty(sum(g.numel() for g in values),dtype=values[0].dtype,device=device)
            torch.cat([g.detach().view(-1) for g in values],out=self.flat)
            self.static_values = views(self.flat,values)
            current = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device);stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):checks(torch,self.static_values,names,trajectory,device)
            current.wait_stream(stream);torch.cuda.synchronize(device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream,capture_error_mode='thread_local'):
                self.norm,self.flags = checks(torch,self.static_values,names,trajectory,device)
        else:
            if layout!=self.layout or list(names)!=self.names or trajectory!=self.trajectory:
                raise ValueError('Captured original gradient layout/names/trajectory changed')
            torch.cat([g.detach().view(-1) for g in values],out=self.flat)
        self.graph.replay()
        flags = self.flags.cpu().tolist()
        if not all(flags[:len(values)]):raise RuntimeError('Nonfinite adapter gradient')
        active = sum(flags[len(values):])
        cpu = self.flat.view(torch.uint8).cpu()
        digest = hashlib.sha256(memoryview(cpu.numpy()))
        snapshot = {}
        audit = self.calls in (0,2)
        if repetition==1 or audit:
            offset = 0
            for index,g in enumerate(values):
                size = g.numel()*g.element_size()
                snapshot[f'parameter_{index}'] = cpu[offset:offset+size].clone().view(g.dtype).reshape(g.shape)
                offset += size
        if audit:
            before = original.native(torch,parameters,names,trajectory,1,device)
            if (before[0].hexdigest()!=digest.hexdigest() or not torch.equal(before[1],self.norm)
                    or before[3]!=active or before[2].keys()!=snapshot.keys()
                    or any(not torch.equal(before[2][k],snapshot[k]) for k in snapshot)):
                raise ValueError('Exact actual original hash/FP64 norm/count/snapshots required')
            self.audits += 1;self.audited_gradients = len(values)
        self.calls += 1;self.passed = self.audits==2
        return digest,self.norm,snapshot if repetition==1 else {},active

    def write(self,output,rank):
        (output/f'rank{rank}.gradient-graph.json').write_text(json.dumps(dict(
            passed=self.passed,calls=self.calls,audits=self.audits,audited_gradients=self.audited_gradients,
            static_input_bytes=self.flat.numel()*self.flat.element_size(),
            scope='Exact native Torch finite/active-A/per-tensor FP64 norm kernels and sequential scalar adds captured once on fixed current-byte copies. Original warmup and real update2 actual hash/norm/count/all snapshots compared bit-for-bit. Original clipping/Adam stay outside graph. No model binary exports.'),indent=2)+'\n')


runner_source = original.runner_source
install_runner = FunctionType(original.install_runner.__code__,
    {**original.install_runner.__globals__,'Validation':Validation})
