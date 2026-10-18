from types import SimpleNamespace

from benchmarks.training_perf import large_sft_ans_input_reuse_records as records
from benchmarks.training_perf import large_sft_ans_input_reuse_probe as worker


class Value:
    is_cuda=True
    def __init__(self,count,dtype='BF16',start=0):self.count=count;self.dtype=dtype;self.start=start;self.device='cuda3'
    def numel(self):return self.count
    def is_contiguous(self):return True
    def data_ptr(self):return 256+self.start
    def view(self,dtype):return dtype,self
    def __getitem__(self,section):return Value(section.stop-(section.start or 0),'U8',section.start or 0)


def test_pack_into_forwards_the_original_integer_kernel_and_supplied_storage(monkeypatch):
    calls=[]
    class Kernel:
        def __getitem__(self,grid):
            def run(*args,**kwargs):calls.append((grid,args,kwargs))
            return run
    monkeypatch.setattr(records.planes,'kernels',lambda:SimpleNamespace(pack_words=Kernel()))
    torch=SimpleNamespace(bfloat16='BF16',uint8='U8',int16='I16')
    value=Value(5);output=Value(10,'U8')
    records.pack_into(torch,value,output)
    assert calls==[((1,),(('I16',value),output,5),dict(num_warps=4))]


def test_one_backing_buffer_reuses_full_shape_and_keeps_tail_offsets(monkeypatch):
    allocations=[];batches=[];packs=[]
    def empty(count,*,device,dtype):
        value=Value(count,dtype);allocations.append(value);return value
    torch=SimpleNamespace(empty=empty,uint8='U8')
    def as_arrays(value,offsets,sizes,*,cuda_stream):
        batch=object();batches.append((batch,value,offsets,sizes,cuda_stream));return batch
    monkeypatch.setattr(records,'pack_into',lambda torch,value,output:packs.append((value,output)))
    backend=records.Backend({});backend.stream=0;backend.nvcomp=SimpleNamespace(as_arrays=as_arrays)
    results=[]
    for tokens in (3,1024,1024,468):
        results.append(backend.input(torch,[Value(tokens*21504),Value(tokens*21504)],tokens))
    assert len(allocations)==1 and allocations[0].numel()==records.WIRE_BYTES==84*2**20
    assert len(batches)==3 and backend.input_reuses==1 and results[1][1] is results[2][1]
    for (batch,value,offsets,sizes,stream),tokens in zip(batches,(3,1024,468)):
        assert value is allocations[0] and offsets==[0,records.FIELD_BYTES] and sizes==[tokens*21504*2]*2 and stream==0
    assert len(packs)==8


def test_close_joins_pending_work_before_releasing_source_and_backing_then_codec(monkeypatch):
    released=[]
    class Wire:
        def __del__(self):released.append('wire')
    class Batch:
        def __init__(self,wire):self.wire=wire
        def __del__(self):released.append('batch')
    class Event:
        def synchronize(self):released.append('event')
    def create():
        backend=records.Backend({});backend.codec=object();backend.wire=Wire()
        backend.inputs[1024]=Batch(backend.wire);backend.pending=[(Event(),backend.inputs[1024])]
        return backend
    def close(self):
        assert self.inputs=={} and self.wire is None and self.pending==[]
        released.append('codec');return dict(all_owners_closed=True)
    monkeypatch.setattr(records.parent.Backend,'close',close)
    backend=create();proof=backend.close()
    assert released==['event','batch','wire','codec'] and backend.retired_owners==1
    assert proof['input_batches_and_wire_released_before_codec_close'] and proof['input_batch_shapes']==[1024]


def test_only_input_preparation_changes_and_old_word_decoder_owner_controls_remain():
    source=records.source()
    assert 'self.initialize(torch)' in source and 'value.numel()%48384 == 0' in source
    assert 'self.hold((wire,arrays,source,encoded,native,views))' in source
    assert records.Backend.decode is records.parent.Backend.decode
    assert worker.run.__code__ is worker.parent.run.__code__ and worker.run.__globals__['fields'].Backend is records.Backend
    assert worker.run.__globals__['_full_fields']==(('gate',21504),('up',21504),('down',5376))
