"""Bounded VMM mapping/lifetime canary; no attention or training admission.

Two bundles of eight 2MiB physical pages visit three padded document ranges.
Exported Torch views must be gone and the old read event complete before unmap.
Physical pages are counted separately from Torch reserved memory.
"""
import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import signal
import time
import weakref

PAGE=2048*512*2
HEAD=32768*512*2
ARENA=3*8*HEAD
PHYSICAL=2*8*PAGE


@dataclass(frozen=True)
class Lease:
    slot:int
    generation:int
    document:int
    page:int


class Array:
    def __init__(self,address):
        self.__cuda_array_interface__=dict(shape=(8,2048,512),strides=(HEAD,1024,2),
            typestr='<i2',data=(address,False),version=3)


class Pages:
    def __init__(self,driver):
        self.driver=driver;self.calls=[];self.phase='setup';self.live={};self.exports={};self.generations=[0,0]
        d=driver
        supported=self.call('cuDeviceGetAttribute',d.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,0)
        assert supported==1,'VMM unsupported'
        self.prop=d.CUmemAllocationProp();self.prop.type=d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type=d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE;self.prop.location.id=0
        self.minimum=self.call('cuMemGetAllocationGranularity',self.prop,d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        self.recommended=self.call('cuMemGetAllocationGranularity',self.prop,d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
        assert PAGE%self.minimum==HEAD%self.minimum==0,'Fixed2048-row page unsupported by actual granularity'
        self.access=d.CUmemAccessDesc();self.access.location=self.prop.location
        self.access.flags=d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.base=int(self.call('cuMemAddressReserve',ARENA,HEAD,0,0))
        self.handles=[[self.call('cuMemCreate',PAGE,self.prop,0) for _ in range(8)] for _ in range(2)]
        self.physical_bytes=PHYSICAL

    def call(self,name,*args):
        began=time.perf_counter();result=getattr(self.driver,name)(*args)
        self.calls.append(dict(phase=self.phase,API=name,seconds=time.perf_counter()-began,status=int(result[0])))
        assert int(result[0])==0,(name,result)
        assert len(result)<=2
        return result[1] if len(result)==2 else None

    def address(self,lease,head=0):return self.base+((lease.document%3)*8+head)*HEAD+lease.page*PAGE

    def owned(self,lease):
        assert self.live.get(lease.slot)==lease,'Stale VMM owner/generation'

    def map(self,slot,document,page):
        assert slot in (0,1) and slot not in self.live and document>=0 and page in (0,15)
        assert all((v.document%3,v.page)!=(document%3,page) for v in self.live.values())
        self.generations[slot]+=1;lease=Lease(slot,self.generations[slot],document,page)
        for head,handle in enumerate(self.handles[slot]):
            address=self.address(lease,head);self.call('cuMemMap',address,PAGE,0,handle,0)
            assert self.call('cuMemGetAccess',self.prop.location,address)==0
            self.call('cuMemSetAccess',address,PAGE,[self.access],1)
            assert self.call('cuMemGetAccess',self.prop.location,address)==3
        self.live[slot]=lease;self.exports[slot]=[];return lease

    def tensor(self,torch,lease):
        self.owned(lease);owner=Array(self.address(lease))
        tensor=torch.as_tensor(owner,device=torch.device('cuda',0))
        assert tensor.data_ptr()==self.address(lease) and tensor.stride()==(HEAD//2,512,1)
        self.exports[lease.slot].append(weakref.ref(owner));return tensor

    def retire(self,lease,event):
        self.owned(lease)
        assert event.query(),'Old CUDA reads are still pending'
        assert all(ref() is None for ref in self.exports[lease.slot]),'Exported storage views remain live'
        for head in range(8):self.call('cuMemUnmap',self.address(lease,head),PAGE)
        del self.live[lease.slot];del self.exports[lease.slot]

    def close(self):
        assert not self.live and not self.exports
        for group in self.handles:
            for handle in group:self.call('cuMemRelease',handle)
        self.call('cuMemAddressFree',self.base,ARENA);self.physical_bytes=0


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def validate_plan(plan):
    assert plan['mode']=='VMM_canary' and plan['updates']==0 and plan['physical_gpu'] in (2,5)
    assert plan['worker_seconds']==180 and plan['GPU_cap_bytes']==plan['host_cap_bytes']==12*2**30
    assert plan['physical_page_bytes']==PAGE and plan['physical_bytes']==PHYSICAL
    assert plan['documents']==6 and plan['idle_busy_rounds']==12
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    return plan


def run(plan,output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[plan['physical_gpu']]
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_VMM_page_canary_v1',passed=False,physical_gpu=plan['physical_gpu'],
        source_sha256=plan['source_sha256'],checks=[],busy_API_windows=[],rejected_pending_reads=0,
        rejected_live_views=0,rejected_stale_owners=0,rejected_reused_generations=0,retained_handle_bit_checks=0,scope=__doc__)
    began=time.monotonic();pool=None
    def publish():
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert report['peak_host_RSS_bytes']<=plan['host_cap_bytes']
        if pool is not None:report['driver_calls']=pool.calls
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180second VMM canary')))
    signal.alarm(plan['worker_seconds'])
    try:
        import torch
        from cuda.bindings import driver
        from safetensors.torch import save_file
        assert torch.version.git_version==plan['expected_torch_commit']
        assert importlib.metadata.version('cuda-bindings')==plan['expected_cuda_bindings_version']
        report.update(torch_commit=torch.version.git_version,cuda_bindings_version=importlib.metadata.version('cuda-bindings'))
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction((plan['GPU_cap_bytes']-PHYSICAL)/torch.cuda.get_device_properties(0).total_memory)
        pool=Pages(driver);pool.phase='bits_and_lifetimes'
        report.update(minimum_granularity=pool.minimum,recommended_granularity=pool.recommended,
            external_physical_bytes=PHYSICAL,reserved_virtual_bytes=ARENA,runtime_uuid=str(torch.cuda.get_device_properties(0).uuid))
        producer,reader,background=(torch.cuda.Stream() for _ in range(3))
        previous=[None,None];old_leases=[None,None]
        for document in range(6):
            for slot,page in enumerate((0,15)):
                lease=pool.map(slot,document,page);view=pool.tensor(torch,lease)
                if old_leases[slot] is not None:
                    try:pool.owned(old_leases[slot])
                    except AssertionError:report['rejected_reused_generations']+=1
                    else:raise AssertionError('Previous generation accepted after remap')
                with torch.cuda.stream(producer):
                    if previous[slot] is not None:
                        assert torch.equal(view,previous[slot]),'Remapped physical handle lost its retained bits'
                        report['retained_handle_bit_checks']+=1
                    pattern=(torch.arange(8*2048*512,device='cuda',dtype=torch.int32)+document*137+slot*53).to(torch.int16).reshape(8,2048,512)
                    alias=view.view(torch.bfloat16);alias.copy_(pattern.view(torch.bfloat16))
                    ready=torch.cuda.Event();ready.record(producer)
                with torch.cuda.stream(reader):
                    reader.wait_event(ready);torch.cuda._sleep(200000000)
                    restored=view.clone();done=torch.cuda.Event();done.record(reader)
                try:pool.retire(lease,done)
                except AssertionError as error:
                    assert str(error)=='Old CUDA reads are still pending';report['rejected_pending_reads']+=1
                else:raise AssertionError('Pending read retired')
                done.synchronize()
                try:pool.retire(lease,done)
                except AssertionError as error:
                    assert str(error)=='Exported storage views remain live';report['rejected_live_views']+=1
                else:raise AssertionError('Live external storage retired')
                # The from_blob storage owns the CUDA-array-interface object;
                # its weakref stays live while either dtype view still exists.
                del view,alias
                pool.retire(lease,done)
                try:pool.owned(lease)
                except AssertionError:report['rejected_stale_owners']+=1
                else:raise AssertionError('Retired owner accepted')
                equal=bool(torch.equal(restored,pattern))
                if not equal:
                    path=output/f'first_difference_doc{document}_slot{slot}.safetensors'
                    save_file(dict(actual=restored.cpu().contiguous(),expected=pattern.cpu().contiguous()),str(path))
                    report['first_difference']=dict(path=str(path),sha256=sha(path))
                report['checks'].append(dict(document=document,slot=slot,page=page,generation=lease.generation,
                    all16bit_patterns_equal=equal,old_read_complete_before_unmap=done.query()))
                publish();assert equal
                previous[slot]=pattern;old_leases[slot]=lease
                assert torch.cuda.memory_reserved()+pool.physical_bytes<=plan['GPU_cap_bytes']
        for phase in ('idle','busy'):
            for repeat in range(plan['idle_busy_rounds']):
                background.synchronize();pool.phase=phase
                with torch.cuda.stream(background):
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    start.record()
                    if phase=='busy':torch.cuda._sleep(20000000*(1+repeat%3))
                    end.record()
                before=end.query();stamp=time.perf_counter()
                lease=pool.map(0,repeat,0)
                # This window never exports a view or submits a page read;
                # reuse the already-complete event instead of adding a sync.
                pool.retire(lease,done)
                elapsed=time.perf_counter()-stamp;after=end.query();end.synchronize()
                report['busy_API_windows'].append(dict(phase=phase,repeat=repeat,CPU_map_unmap_window_seconds=elapsed,
                    unrelated_stream_complete_before=before,unrelated_stream_complete_after=after,
                    unrelated_stream_span_seconds=start.elapsed_time(end)/1000))
        for stream in (producer,reader,background):stream.synchronize()
        assert report['rejected_pending_reads']==report['rejected_live_views']==report['rejected_stale_owners']==12
        assert report['rejected_reused_generations']==report['retained_handle_bit_checks']==10
        assert any(not row['unrelated_stream_complete_before'] for row in report['busy_API_windows'] if row['phase']=='busy')
        report['peak_Torch_reserved_plus_external_bytes']=torch.cuda.max_memory_reserved()+PHYSICAL
        assert report['peak_Torch_reserved_plus_external_bytes']<=plan['GPU_cap_bytes']
        pool.phase='cleanup';pool.close()
        report.update(passed=True,all12_page_bundle_copies_exact=True,all_mappings_handles_and_reservations_released=True,
            external_physical_bytes_after_cleanup=pool.physical_bytes,attention_admitted=False,model_memory_admitted=False,MFU_qualified=False)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began;publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(validate_plan(json.loads(args.plan.read_text())),args.output)
