"""Fixed K/V aliases for the six natural documents and stage-specific maps.

Retain the screened page ownership and attention math. Unlike the standalone
three-document proof, every CUDA allocation/export names its visible ordinal.
Physical page counts come from the fixed stage schedule, with at most21 bundles.
"""
from types import FunctionType
import weakref

try:
    from . import large_sft_static_KV_frame as parent
except ImportError:
    import large_sft_static_KV_frame as parent

alias=parent.alias
PAGE=alias.PAGE
HEAD=alias.HEAD
ARENA=6*8*HEAD
TOTALS=(32140,32101,32212,32142,32078,32157)


def slots(mapping):
    assert len(mapping)==6 and all(len(row)==16 and len(set(row))==16 for row in mapping)
    colors={slot for row in mapping for slot in row}
    count=len(colors)
    assert 16<=count<=21 and colors==set(range(count))
    return count


class Pages(alias.Pages):
    def __init__(self,driver,mapping,device_index):
        count=slots(mapping);assert device_index in range(6)
        self.driver=driver;self.mapping=mapping;self.device_index=device_index
        self.calls=[];self.phase='setup';self.exports=[];d=driver
        device=self.call('cuDeviceGet',device_index)
        assert self.call('cuDeviceGetAttribute',d.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,device)==1
        self.prop=d.CUmemAllocationProp();self.prop.type=d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type=d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE;self.prop.location.id=device_index
        self.minimum=self.call('cuMemGetAllocationGranularity',self.prop,d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        assert PAGE%self.minimum==0
        self.access=d.CUmemAccessDesc();self.access.location=self.prop.location
        self.access.flags=d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.base=int(self.call('cuMemAddressReserve',ARENA,HEAD,0,0))
        self.handles=[[self.call('cuMemCreate',PAGE,self.prop,0) for _ in range(8)] for _ in range(count)]
        self.physical_bytes=count*8*PAGE
        for doc,row in enumerate(mapping):
            for page,slot in enumerate(row):
                for head,handle in enumerate(self.handles[slot]):
                    address=self.address(doc,page,head);self.call('cuMemMap',address,PAGE,0,handle,0)
                    assert self.call('cuMemGetAccess',self.prop.location,address)==0
                    self.call('cuMemSetAccess',address,PAGE,[self.access],1)
                    assert self.call('cuMemGetAccess',self.prop.location,address)==3

    def tensor(self,torch,doc):
        assert doc in range(6) and torch.cuda.current_device()==self.device_index
        device=torch.device('cuda',self.device_index)
        owner=alias.Array(self.address(doc));tensor=torch.as_tensor(owner,device=device)
        assert tensor.device==device and tensor.data_ptr()==self.address(doc) and tensor.stride()==(HEAD//2,512,1)
        self.exports.append(weakref.ref(owner));return tensor

    def close(self,events):
        assert events and all(event.query() for event in events),'Old CUDA reads are still pending'
        assert all(ref() is None for ref in self.exports),'Exported storage views remain live'
        self.phase='cleanup'
        for doc in range(6):
            for page in range(16):
                for head in range(8):self.call('cuMemUnmap',self.address(doc,page,head),PAGE)
        for group in self.handles:
            for handle in group:self.call('cuMemRelease',handle)
        self.call('cuMemAddressFree',self.base,ARENA);self.physical_bytes=0


class Replay(alias.Replay):
    def __init__(self,mapping):
        slots(mapping);self.mapping=mapping;self.cycle=-1;self.live={};self.retired={}
        self.reuses=self.pending_reuses=self.acquires=self.releases=self.peak=0
        self.prefix=[0]*6;self.mode=['closed']*6

    def begin(self):
        assert not self.live and self.prefix==[0]*6 and self.mode==['closed']*6
        self.cycle+=1;self.mode=['forward']*6


# Only natural lengths differ in these methods. Preserve the exact screened
# ownership, page-retirement and wait-event logic, including all rejection paths.
def replay_method(name):
    original=getattr(alias.Replay,name)
    return FunctionType(original.__code__,{**original.__globals__,'TOTALS':TOTALS},name)


for _name in ('write','begin_backward','read'):setattr(Replay,_name,replay_method(_name))


class Site(parent.Site):
    def __init__(self,torch,mapping,device_index):
        from cuda.bindings import driver
        assert torch.cuda.current_device()==device_index
        self.torch=torch;self.pages=Pages(driver,mapping,device_index);self.ledger=Replay(mapping)
        self.setup_calls=len(self.pages.calls);self.pages.phase='attention'

    def values(self,frame,torch,total,device,document):
        assert torch is self.torch and total==TOTALS[document]
        assert device==torch.device('cuda',self.pages.device_index)
        frame.alias_site=self;frame.alias_document=document
        all_heads=self.pages.tensor(torch,document).view(torch.bfloat16)
        return all_heads[:4,:total].unsqueeze(0),all_heads[4:,:total].unsqueeze(0)

    def close(self):
        assert not self.ledger.live and self.ledger.mode==['closed']*6
        self.pages.close(list(self.ledger.retired.values()))


provider=parent.provider
