"""One native FW/VJP with sparse CPU copies; original arithmetic is unchanged."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from types import ModuleType

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-attention-sparse-stage-'
spec = importlib.util.spec_from_file_location('sparse_stage_original_integration',
    HERE/'baseline32k-large-attention-fused-op-integration-v1.py')
original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
POLICY = original.POLICY
LIMITS = dict(original.LIMITS,root_queue_timeout_seconds=45,worker_timeout_seconds=30)
Y_ROWS = ((30,1),(370,18),(701,29),(720,8),(863,3),(1040,0),(1048,28),(1070,31),
    (1123,5),(1134,27),(1157,1),(1177,27),(1618,22),(1708,25),(1712,17))
GQ_ROWS = (624,1450,1632,1904,3155,3326,4849,4903)
CAPTURE = dict(Y_rows=[list(row) for row in Y_ROWS],gQ_flat_rows=list(GQ_ROWS),
    payload_bytes_max=32*2**20,CPU_copy_bytes_max=8*2**20,
    native_calls=dict(FW=1,VJP=1),arithmetic_changed=False,reference_recomputed=False,
    source_scope='Historical1924 native stage diagnosis only; no numerical or timing qualification')
EDITS = [
    ('        p = logits.masked_fill(~mask,-float("inf")).softmax(dim=-1)',
     '        p = logits.masked_fill(~mask,-float("inf")).softmax(dim=-1)\n'
     '        _capture.probability(phase,start,end,kstart,head,groups,logits,p)'),
    ('        return high,low',
     '        _capture.pack(phase,high,low)\n        return high,low'),
    ('                ds_high,ds_low = _fused_pack(p,dp,delta,start,total,window,groups)',
     '                ds_high,ds_low = _fused_pack(p,dp,delta,start,total,window,groups)\n'
     '                _capture.gradient(start,end,kstart,head,groups,dp,delta,ds_high,ds_low)'),
]


def sources():
    core,pointwise,provider = original.sources(False)
    before = core
    for old,new in EDITS:
        if core.count(old) != 1: raise ValueError('One original native capture seam')
        core = core.replace(old,new,1)
    inverse = core
    for old,new in reversed(EDITS):
        if inverse.count(new) != 1: raise ValueError('Unique native capture inverse')
        inverse = inverse.replace(new,old,1)
    if inverse != before: raise ValueError('Original entire arithmetic body preserved')
    ast.parse(core)
    return core,pointwise,provider


class Capture:
    def __init__(self,torch,output):
        self.torch,self.output,self.rows,self.offset,self.context = torch,output,{},0,None
        output.mkdir(); self.path=output/'payload.bin'; self.handle=self.path.open('xb')
        self.deadline=time.monotonic()+30

    def save(self,tensor):
        if time.monotonic()>self.deadline: raise TimeoutError('Bounded diagnostic capture')
        size=tensor.numel()*tensor.element_size()
        if size>CAPTURE['CPU_copy_bytes_max'] or self.offset+size>CAPTURE['payload_bytes_max']:
            raise ValueError('Bounded sparse output and CPU plane')
        # CPU copy precedes every contiguous conversion; no new CUDA plane.
        cpu=tensor.detach().to('cpu').contiguous()
        raw=cpu.view(self.torch.uint8).numpy().tobytes(); del cpu
        if len(raw)!=size: raise ValueError('Complete represented CPU bytes')
        row=dict(offset=self.offset,bytes=size,dtype=str(tensor.dtype),shape=list(tensor.shape),
            original_GPU_stride=list(tensor.stride()),sha256=hashlib.sha256(raw).hexdigest())
        self.handle.write(raw); self.offset+=size
        return row

    def selected(self,phase,start,end,head,groups):
        candidates=Y_ROWS if phase=='forward' else tuple((row%1924,row//1924) for row in GQ_ROWS)
        return [(position,h) for position,h in candidates if start<=position<end and head<=h<head+groups]

    def probability(self,phase,start,end,kstart,head,groups,logits,p):
        self.context=(phase,start,end,kstart,head,groups)
        for position,h in self.selected(phase,start,end,head,groups):
            key=f'{phase}:{h}:{position}'
            if key in self.rows: raise ValueError('No repeated native probability row')
            self.rows[key]=dict(phase=phase,head=h,position=position,query_start=start,query_end=end,
                key_start=kstart,key_end=end,groups=groups,query_scale=1,window=None,
                tensors=dict(logits=self.save(logits[h-head,position-start]),
                    probability=self.save(p[h-head,position-start])))

    def pack(self,phase,high,low):
        if phase!='forward': return
        actual,start,end,kstart,head,groups=self.context
        if actual!=phase: raise ValueError('Actual preceding probability ownership')
        for position,h in self.selected(phase,start,end,head,groups):
            key=f'{phase}:{h}:{position}'; row=(h-head)*(end-start)+position-start
            self.rows[key]['tensors'].update(probability_high=self.save(high[row]),probability_low=self.save(low[row]))

    def gradient(self,start,end,kstart,head,groups,dp,delta,high,low):
        if self.context!=('backward',start,end,kstart,head,groups):
            raise ValueError('Exact native probability/gradient context')
        for position,h in self.selected('backward',start,end,head,groups):
            self.rows[f'backward:{h}:{position}']['tensors'].update(
                dP=self.save(dp[h-head,position-start]),delta=self.save(delta[h-head,position-start]),
                dS_high=self.save(high[h-head,position-start]),dS_low=self.save(low[h-head,position-start]))


def run(torch,q,k,v,incoming,*,fixture_receipt,reference_tensors,capture_output,enabled=False,counter_evidence=None):
    if enabled is not True: raise RuntimeError('Original root admission required')
    original.fixture_gate(fixture_receipt,q.shape[2])
    capture=Capture(torch,Path(capture_output))
    core,pointwise,provider=sources(); namespace={}
    exec(compile(pointwise,__file__+':original_pointwise','exec'),namespace)
    module=ModuleType('sparse_native_original_math')
    module.__dict__.update(_capture=capture,_fused_pack=namespace['_pointwise'](torch,provider._bind_kernel()))
    exec(compile(core,__file__+':native_capture','exec'),module.__dict__)
    native=provider._load('fill').create(torch,module.create(torch,enabled=True),enabled=True)
    start=time.monotonic()
    try:
        native.validate(q,k,v,incoming,window=None)
        if native.flags()!=[True,False,False,False,False]: raise ValueError('Original strict precision/determinism flags')
        output=native.forward(q,k,v,None)
        gradients=native.vjp(q,k,v,incoming,None)
        torch.cuda.synchronize(q.device)  # Joined native operation completion; diagnostic only.
        for position,head in Y_ROWS:
            capture.rows[f'forward:{head}:{position}']['tensors']['native_Y']=capture.save(output[0,position,head])
        for row in GQ_ROWS:
            head,position=divmod(row,1924)
            capture.rows[f'backward:{head}:{position}']['tensors']['native_gQ']=capture.save(gradients[0][0,head,position])
        retained=dict(gK=capture.save(gradients[1]),gV=capture.save(gradients[2]))
        if len(capture.rows)!=len(Y_ROWS)+len(GQ_ROWS): raise ValueError('Every actual prescribed sparse row completed')
        capture.handle.close()
        payload=dict(path=str(capture.path),sha256=original.numeric.sha(capture.path),bytes=capture.offset)
        manifest=dict(schema='baseline32k_native_sparse_stage_capture_v1',completed=True,
            fixture_receipt=fixture_receipt,capture_contract=CAPTURE,rows=list(capture.rows.values()),
            retained_native_KV=retained,payload=payload,native_calls_completed=dict(FW=1,VJP=1),
            original_native_ledger=dict(native.ledger),source_inverse_verified=True,
            original_forward_pointwise_sha256=hashlib.sha256(pointwise.encode()).hexdigest(),
            cleanup_scope='Native FW/VJP returned and joined; outer worker owns CUDA/cache/drain cleanup')
        path=capture.output/'manifest.json'
        with path.open('x') as handle: json.dump(manifest,handle,indent=2,allow_nan=False);handle.write('\n')
        del output,gradients
        return dict(status='native_sparse_stage_capture_complete',fixture_receipt=fixture_receipt,
            captured_manifest=dict(path=str(path),sha256=original.numeric.sha(path)),capture_contract=CAPTURE,
            wall_seconds_diagnostic=time.monotonic()-start,peak_reserved_bytes=torch.cuda.max_memory_reserved(q.device),
            policy=POLICY,numerical_qualified=False,pilot_quality_qualified=False,useful_MFU=None,
            timing_qualified=False,scope='Sparse native diagnostic, with CPU observation copies; no throughput or quality result')
    finally:
        capture.handle.close()


if __name__=='__main__':
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"fixture_payload_reads":0}')
