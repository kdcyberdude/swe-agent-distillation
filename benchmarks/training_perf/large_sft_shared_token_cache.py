"""Raw host records shared by document caches, with original lossless MLP.

The pool is allocated once per decoder. Each record retains its owner,
generation and committed version through payload and lookahead reads. Retire
only after the payload H2D has been queued on the pool's common copy stream.
This backend still requires canonical decoder and memory/performance proofs.
"""
import inspect
import textwrap

try:
    from . import large_sft_lossless_MLP_stage as parent
except ImportError:
    import large_sft_lossless_MLP_stage as parent

values=parent.values
replace=parent.parent.stage.fast.local.attention.replace

PUT_SEAMS=[
    ('    try:\n        payload=pack(',
     '    try:\n        lease=self.pool.acquire(self.document,start,end-start)\n'
     '        self.leases[start]=lease\n        payload=pack(',1),
    ('            self.host[start*self.host_width:end*self.host_width].copy_(payload,non_blocking=True)',
     '            self.pool.values[lease.slot][:(end-start)*self.host_width].copy_(payload,non_blocking=True)\n'
     '            self.pool.written(lease,self.stream)',1),
]
PREFETCH_SEAMS=[
    ('            payload=self.host[start*self.host_width:end*self.host_width].to(self.device,non_blocking=True)',
     '            payload=self.pool.read(self.leases[start])[:(end-start)*self.host_width].to(self.device,non_blocking=True)\n'
     '            self.pool.read_enqueued(self.leases[start],self.stream)',1),
]
REPORT_SEAMS=[
    ('host_capacity_bytes=self.host.numel()*2',
     'host_capacity_bytes=self.pool.values[0].untyped_storage().nbytes()',1),
]


def raw_source(name):
    function=getattr(values.Cache,name)
    seams={'put':PUT_SEAMS,'prefetch':PREFETCH_SEAMS,'report':REPORT_SEAMS}[name]
    return replace(textwrap.dedent(inspect.getsource(function)),seams)


_raw=dict(vars(values))
for _name in ('put','prefetch','report'):
    exec(compile(raw_source(_name),__file__+':shared_'+_name,'exec'),_raw)
_put_raw,_prefetch_raw,_report_raw=(_raw[name] for name in ('put','prefetch','report'))
_compressed={**vars(parent),'_put_raw':_put_raw,'_report_raw':_report_raw}
_compressed_put_source=replace(textwrap.dedent(inspect.getsource(parent.Cache.put)),[
    ('assert start not in self.encoded','assert start not in self.encoded and start not in self.leases',1),
    ('super().put(start,fields)','_put_raw(self,start,fields)',1),
])
_compressed_report_source=replace(textwrap.dedent(inspect.getsource(parent.Cache.report)),[
    ('super().report()','_report_raw(self)',1),
])
exec(compile(_compressed_put_source,__file__+':original_compressed_put','exec'),_compressed)
exec(compile(_compressed_report_source,__file__+':original_compressed_report','exec'),_compressed)


class Cache(parent.Cache):
    def __init__(self,torch,device,stream,*,GPU_MLP=False,capacity=32212,pool,document):
        assert device.type=='cuda' and capacity==32212 and stream is pool.copy_stream
        self.torch,self.device,self.stream=torch,device,stream
        self.host_fields=values.ROOT if GPU_MLP else values.FIELDS
        self.host_width=sum(width for _,width in self.host_fields)
        assert all(value.numel()==1024*self.host_width and value.is_pinned() for value in pool.values)
        self.pool,self.document,self.leases=pool,document,{}
        self.gpu=None;self.capacity=capacity;self.pending=None
        self.forward_cursor=self.backward_cursor=None;self.events=[]
        self.puts=self.prefetches=self.takes=0;self.closed=True
        self.compressed_GPU_MLP=GPU_MLP;self.encoded={};self.bytes=self.peak_bytes=0
        self.encodes=self.decodes=self.root_reads=0

    def begin(self,total):
        assert not self.leases
        super().begin(total);self.root_reads=0

    put=_compressed['put']
    prefetch=_prefetch_raw

    def take(self,start):
        fields=super().take(start)
        self.pool.retire(self.leases[start]);del self.leases[start]
        return fields

    def check(self,start):return self.pool.read(self.leases[start])

    def freeze(self):
        self.forward_cursor.finish()
        assert len(self.leases)==(self.total+1023)//1024
        for start,lease in self.leases.items():
            assert lease.document==self.document and lease.start==start
            assert lease.tokens==min(1024,self.total-start)
            self.check(start)

    def root_source(self,start):
        length=min(1024,self.total-start)
        assert length==self.leases[start].tokens
        return self.check(start)[:length*5376].view(1,length,5376)

    def root_read_enqueued(self,start):
        self.pool.read_enqueued(self.leases[start],self.stream);self.root_reads+=1

    def finish(self):
        super().finish();assert not self.leases

    def report(self):
        return {**_compressed['report'](self),'shared_host_slots':True,'document_owner':self.document,
            'physical_host_slots':len(self.pool.values),'lookahead_root_reads':self.root_reads,
            'retained_host_leases':len(self.leases)}
