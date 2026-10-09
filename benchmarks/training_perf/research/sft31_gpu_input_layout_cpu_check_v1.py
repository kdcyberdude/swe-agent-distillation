"""CPU-only represented-bit layout/one-layer/source seam tests, no real Torch."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace

HERE=Path(__file__).resolve().parent
PROTOTYPE=HERE/'sft31_gpu_input_layout_v1.py'


def require(value,message):
    if not value:raise ValueError(message)


def fails(call):
    try:call()
    except RuntimeError:return
    raise ValueError('Expected source/cache rejection')


def main(output):
    loader=importlib.util.spec_from_file_location('gpu_layout_cpu_prototype',PROTOTYPE)
    module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module)
    transforms=[];uploads=[];current=[0]
    class Device:
        def __init__(self,kind,index=0):self.type,self.index=kind,index
        def __eq__(self,other):return isinstance(other,Device) and (self.type,self.index)==(other.type,other.index)
    cpu=Device('cpu');cuda=Device('cuda')
    class Tensor:
        def __init__(self,data,dtype,device=cpu):
            self.data=tuple(tuple(row) for row in data);self.dtype=dtype;self.device=device
            self.shape=(len(self.data),len(self.data[0]));self.requires_grad=False;self._version=0
        def numel(self):return self.shape[0]*self.shape[1]
        def element_size(self):return 4 if self.dtype=='int32' else 2
        def is_contiguous(self):return True
        def to(self,device):
            if self.device==device:return self
            uploads.append(self.numel()*self.element_size());return Tensor(self.data,self.dtype,device)
        def t(self):transforms.append(('transpose',self.device.type));return Tensor(tuple(zip(*self.data)),self.dtype,self.device)
        def contiguous(self):transforms.append(('contiguous',self.device.type));return self
    def cat(tensors,dim):
        require(dim==0 and all(t.dtype==tensors[0].dtype and t.device==tensors[0].device for t in tensors),'Wrong concat contract')
        transforms.append(('cat',tensors[0].device.type));return Tensor(tuple(row for t in tensors for row in t.data),tensors[0].dtype,tensors[0].device)
    torch=ModuleType('torch');torch.int32='int32';torch.bfloat16='BF16';torch.device=Device
    torch.cuda=SimpleNamespace(current_device=lambda:current[0]);torch.cat=cat
    bits={}
    for stem,n in (('q',2),('k',1),('gate',2),('up',2)):
        bits[stem+'.weight_packed']=Tensor([[100*i+j for j in range(4)] for i in range(n)],'int32')
        bits[stem+'.weight_scale']=Tensor([[0x3f80+i] for i in range(n)],'BF16')
    class Reader:
        def get_tensor(self,key):
            v=bits[key];return Tensor(v.data,v.dtype)
    @contextmanager
    def safe_open(path,framework,device):
        require(framework=='pt' and device=='cpu','Host source must remain CPU');yield Reader()
    safetensors=ModuleType('safetensors');safetensors.safe_open=safe_open
    originals={name:sys.modules.get(name) for name in ('torch','safetensors')}
    sys.modules.update(torch=torch,safetensors=safetensors)
    try:
        stat=[1,2,3,4];sentinel=object()
        native=SimpleNamespace(checkpoint_stat=lambda path:stat.copy(),_CPU_PREPARED_MIRROR_ENABLED=False,
            _CPU_INPUT_LAYOUT_CACHE_ENABLED=True,_CPU_CACHE={},_GPU_CACHE={},_METRICS={'native_forward_calls':0},
            _cpu_input_layout=sentinel,_native_prepared=sentinel,_native_forward=sentinel,NativeMarlinFixedBase=sentinel,
            clear_native_marlin_caches=lambda:None)
        require(native._cpu_input_layout is sentinel,'Default changed before install')
        handler=module.install(native)
        require(native._native_prepared is native._native_forward is native.NativeMarlinFixedBase is sentinel,'Original math/preparation seam changed')
        def spec(stems,layer=4):
            return {'path':'/immutable/model.safetensors','checkpoint_stat':stat.copy(),'layer':layer,
                'group_stems':stems,'group_shape':(sum(bits[s+'.weight_packed'].shape[0] for s in stems),32)}
        row=spec(('q','k','k'))
        first=len(transforms);q,s=handler(row)
        require(all(device=='cuda' for _,device in transforms[first:]),'Candidate transformed data on CPU')
        expected_q=cat([bits[x+'.weight_packed'] for x in row['group_stems']],0).t().contiguous()
        expected_s=cat([bits[x+'.weight_scale'] for x in row['group_stems']],0).t().contiguous()
        require(q.data==expected_q.data and s.data==expected_s.data,'Represented bits/orientation/repeatedK changed')
        require(q.to(cuda) is q and s.to(cuda) is s,'Existing caller .to(currentCUDAdevice) is not a no-op')
        require(handler.stats['logical_uploaded_bytes']==54 and handler.stats['logical_group_input_bytes']==72,'Unique upload vs repeatedK accounting wrong')
        require(all(t.device.type=='cpu' for pair in handler.rows.values() for t in pair),'CUDA tensor retained in host cache')
        handler(row);require(handler.stats['host_rowmajor_hits']==1,'Warm row cache missed')
        handler.rows['q'][0]._version+=1;fails(lambda:handler(row))
        native.clear_native_marlin_caches();require(not handler.rows and handler.bytes==0,'Original fullclear did not evict host rows')
        handler(row);handler(spec(('gate','up'),5));require(handler.layer==5 and set(handler.rows)=={'gate','up'} and handler.stats['host_rowmajor_evictions']==1,'Cross-layer eviction wrong')
        current[0]=1;fails(lambda:handler(spec(('gate','up'),5)));current[0]=0
        changed=spec(('gate','up'),5);changed['checkpoint_stat']=[9,9,9,9];fails(lambda:handler(changed))
        changed=spec(('gate','up'),5);changed['path']='/different/model.safetensors';fails(lambda:handler(changed))
        handler.clear();handler.layer=5;handler.bytes=module.HOST_LIMIT_BYTES;fails(lambda:handler(spec(('q','k','k'),5)))
    finally:
        for name,value in originals.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    prior=json.loads((HERE/'sft31-packed-overlap-trace-v2-plan.json').read_text())
    groups=[]
    for layer in prior['layers']:
        rows={p['stem'].rsplit('.',1)[-1]:p for p in layer['projections']}
        qkv=(rows['q_proj'],rows['k_proj'],rows.get('v_proj',rows['k_proj']))
        for name,members in [('qkv',qkv),('gate_up',(rows['gate_proj'],rows['up_proj'])),('o',(rows['o_proj'],)),('down',(rows['down_proj'],))]:
            n=sum(p['shape'][0] for p in members);k=members[0]['shape'][1]
            groups.append({'layer':layer['actual_layer'],'name':name,'shape':[n,k],
                'ordered_bytes':n*k*9//16,'unique_upload_bytes':sum(p['shape'][0]*k*9//16 for p in {p['stem']:p for p in members}.values())})
    largest=max(g['ordered_bytes'] for g in groups)
    require(largest==130056192 and max(sum(g['ordered_bytes'] for g in groups if g['layer']==layer) for layer in (4,5))==306561024,'Actual pinned group budget changed')
    report={'status':'CPU_PREPARATION_PASS_GPU_UNMEASURED','GPU_calls':0,
        'represented_int32_BF16_bits_and_GPU_transpose_concat_orientation_mock_exact':True,
        'full_attention_repeatedK_preserved_unique_upload_count_separate':True,
        'default_off_and_original_native_preparation_FW_VJP_unchanged':True,
        'currentCUDAdevice_to_noop_mock':True,'CPU_only_row_cache_warm_hit_eviction_version_stat_identity_device_budget_checks':True,
        'actual_pinned_shape_groups':groups,'largest_group_bytes':largest,'conservative_prepared_cache_plus_transient_bytes':306561024+3*largest,
        'scope':'Only pure metadata/source/bit-copy/cache mocks; no actual GPU layout/repack/performance claim.',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(),PROTOTYPE,HERE/'sft31_gpu_input_layout_operation_v1.py')}}
    with output.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps({'status':report['status'],'GPU_calls':0,'output':str(output)}))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
