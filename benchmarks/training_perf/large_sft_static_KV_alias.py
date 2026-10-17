"""Fixed three-document K/V aliases with explicit physical-page ownership.

All virtual mappings are made once. A released page is reused only after a
stream waits for its previous reader; live exported views survive until final
cleanup. This is a memory proof helper, not an attention implementation.
"""
import weakref

try:
    from . import large_sft_VMM_canary as base
except ImportError:
    import large_sft_VMM_canary as base

PAGE=base.PAGE
HEAD=base.HEAD
ARENA=base.ARENA
PHYSICAL=21*8*PAGE
TOTALS=(32212,32101,32212)


class Array:
    def __init__(self,address):
        self.__cuda_array_interface__=dict(shape=(8,32768,512),strides=(HEAD,1024,2),
            typestr='<i2',data=(address,False),version=3)


class Pages:
    call=base.Pages.call

    def __init__(self,driver,mapping):
        validate_mapping(mapping)
        self.driver=driver;self.mapping=mapping;self.calls=[];self.phase='setup';self.exports=[]
        d=driver
        assert self.call('cuDeviceGetAttribute',d.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,0)==1
        self.prop=d.CUmemAllocationProp();self.prop.type=d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type=d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE;self.prop.location.id=0
        self.minimum=self.call('cuMemGetAllocationGranularity',self.prop,d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        assert PAGE%self.minimum==0
        self.access=d.CUmemAccessDesc();self.access.location=self.prop.location
        self.access.flags=d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.base=int(self.call('cuMemAddressReserve',ARENA,HEAD,0,0))
        self.handles=[[self.call('cuMemCreate',PAGE,self.prop,0) for _ in range(8)] for _ in range(21)]
        self.physical_bytes=PHYSICAL
        for doc in range(3):
            for page,slot in enumerate(mapping[doc]):
                for head,handle in enumerate(self.handles[slot]):
                    address=self.address(doc,page,head);self.call('cuMemMap',address,PAGE,0,handle,0)
                    assert self.call('cuMemGetAccess',self.prop.location,address)==0
                    self.call('cuMemSetAccess',address,PAGE,[self.access],1)
                    assert self.call('cuMemGetAccess',self.prop.location,address)==3

    def address(self,doc,page=0,head=0):return self.base+(doc*8+head)*HEAD+page*PAGE

    def tensor(self,torch,doc):
        assert doc in range(3)
        owner=Array(self.address(doc));tensor=torch.as_tensor(owner,device=torch.device('cuda',0))
        assert tensor.data_ptr()==self.address(doc) and tensor.stride()==(HEAD//2,512,1)
        self.exports.append(weakref.ref(owner));return tensor

    def close(self,events):
        assert events and all(event.query() for event in events),'Old CUDA reads are still pending'
        assert all(ref() is None for ref in self.exports),'Exported storage views remain live'
        self.phase='cleanup'
        for doc in range(3):
            for page in range(16):
                for head in range(8):self.call('cuMemUnmap',self.address(doc,page,head),PAGE)
        for group in self.handles:
            for handle in group:self.call('cuMemRelease',handle)
        self.call('cuMemAddressFree',self.base,ARENA);self.physical_bytes=0


def validate_mapping(mapping):
    assert len(mapping)==3 and all(len(row)==16 and len(set(row))==16 for row in mapping)
    assert set(slot for row in mapping for slot in row)==set(range(21))


class Replay:
    def __init__(self,mapping):
        validate_mapping(mapping);self.mapping=mapping;self.cycle=-1;self.live={};self.retired={}
        self.reuses=self.pending_reuses=self.acquires=self.releases=self.peak=0
        self.prefix=[0]*3;self.mode=['closed']*3

    def begin(self):
        assert not self.live and self.prefix==[0]*3 and self.mode==['closed']*3
        self.cycle+=1;self.mode=['forward']*3

    def owned(self,owner):
        cycle,doc,page=owner;slot=self.mapping[doc][page]
        assert self.live.get(slot)==owner,'Stale physical page owner'

    def write(self,doc,start,end,stream):
        assert self.mode[doc]=='forward' and start==self.prefix[doc]
        assert start%1024==0 and end==min(start+1024,TOTALS[doc])
        fresh=list(range((start+2047)//2048,(end+2047)//2048))
        assert all(self.mapping[doc][page] not in self.live for page in fresh),'Physical page still live'
        for page in fresh:
            slot=self.mapping[doc][page]
            if slot in self.retired:
                event=self.retired[slot];self.pending_reuses+=not event.query()
                stream.wait_event(event);self.reuses+=1
            self.live[slot]=(self.cycle,doc,page);self.acquires+=1
        self.prefix[doc]=end;self.check_prefix(doc,end);self.peak=max(self.peak,len(self.live))

    def check_prefix(self,doc,end):
        for page in range((end+2047)//2048):self.owned((self.cycle,doc,page))

    def begin_backward(self,doc):
        assert self.mode[doc]=='forward' and self.prefix[doc]==TOTALS[doc]
        self.mode[doc]='backward'

    def read(self,doc,start,end):
        assert self.mode[doc]=='backward' and end==self.prefix[doc]
        assert start%1024==0 and end==min(start+1024,TOTALS[doc])
        self.check_prefix(doc,end)

    def retire(self,doc,start,end,event):
        self.read(doc,start,end)
        for page in range((start+2047)//2048,(end+2047)//2048):
            slot=self.mapping[doc][page];assert self.live.pop(slot)==(self.cycle,doc,page)
            self.retired[slot]=event;self.releases+=1
        self.prefix[doc]=start

    def finish(self,doc):
        assert self.mode[doc]=='backward' and self.prefix[doc]==0
        self.mode[doc]='closed'
