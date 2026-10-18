"""Exact field-addressable ANS records with bounded asynchronous owners.

Each field has its own aligned compressed stream, so root reconstruction can
borrow down before gate/up. Native parents stay alive through the last copy or
integer unpack event. This backend still needs operation and decoder proofs.
"""
import gc
import sys

try:
    from . import large_sft_ans_byte_planes as planes
    from . import large_sft_ans_probe as probe
    from . import large_sft_ans_torch_allocator as allocation
except ImportError:
    import large_sft_ans_byte_planes as planes
    import large_sft_ans_probe as probe
    import large_sft_ans_torch_allocator as allocation

FIELDS = (('gate',21504),('up',21504),('down',5376))


def layout(tokens, sizes):
    assert type(tokens) is int and 0 < tokens <= 1024
    assert len(sizes) == 3 and all(type(size) is int and size > 0 for size in sizes)
    offset = 0
    fields = []
    for (name, width), size in zip(FIELDS, sizes):
        fields.append(dict(name=name, values=tokens*width, offset=offset, bytes=size))
        offset += (size+15)//16*16
    return dict(format='ANS_sign_mantissa_exponent_fields_v1', tokens=tokens,
        values=tokens*48384, fields=fields, bytes=offset)


class Backend:
    def __init__(self, plan):
        self.plan = plan
        self.codec = self.torch = self.nvcomp = self.device = self.stream = None
        self.configs = {}
        self.pending = []
        self.encoded = self.decoded_fields = self.batches = 0
        self.pending_peak = self.backpressure_waits = self.retired_owners = 0
        self.bytes = self.padding_bytes = 0
        self.closed = False

    def service(self):
        while self.pending and self.pending[0][0].query():
            self.pending.pop(0)
            self.retired_owners += 1
        if len(self.pending) == 2:
            self.pending[0][0].synchronize()
            self.pending.pop(0)
            self.retired_owners += 1
            self.backpressure_waits += 1
        assert len(self.pending) < 2

    def hold(self, refs):
        event = self.torch.cuda.Event()
        event.record(self.torch.cuda.current_stream(self.device))
        self.pending.append((event, refs))
        self.pending_peak = max(self.pending_peak, len(self.pending))
        assert self.pending_peak <= 2

    def initialize(self, torch):
        assert not self.closed
        if self.codec is None:
            self.torch = torch
            self.device = torch.cuda.current_device()
            self.stream = torch.cuda.current_stream(self.device).cuda_stream
            sys.path.insert(0, self.plan['codec_directory'])
            from nvidia import nvcomp
            self.identity = probe.codec_identity(nvcomp, self.plan)
            self.nvcomp = nvcomp
            self.allocation_context = allocation.binding(torch, nvcomp, [3,0])
            self.allocation_proof = self.allocation_context.__enter__()
            try:
                self.codec = nvcomp.Codec(algorithm='ANS', data_type='|u1',
                    device_id=self.device, cuda_stream=self.stream, uncomp_chunk_size=262144,
                    execution_policy=nvcomp.ExecutionPolicy.LATENCY)
            except BaseException:
                self.allocation_context.__exit__(*sys.exc_info())
                self.closed = True
                raise
        assert self.torch is torch and torch.cuda.current_device() == self.device
        assert torch.cuda.current_stream(self.device).cuda_stream == self.stream
        self.service()

    def configuration(self, sizes):
        key = tuple(sizes)
        if key not in self.configs:
            cc = self.codec.compression_config(list(key))
            self.configs[key] = cc, self.codec.decompression_config(cc)
        return self.configs[key]

    def encode(self, torch, value):
        self.initialize(torch)
        assert value.is_cuda and value.device.index == self.device
        assert value.dtype == torch.bfloat16 and value.is_contiguous() and value.ndim == 1
        assert value.numel()%48384 == 0
        tokens = value.numel()//48384
        assert 0 < tokens <= 1024
        parts = value.split([tokens*width for _,width in FIELDS])
        wire = [planes.pack(torch, part) for part in parts]
        arrays = [self.nvcomp.as_array(part, cuda_stream=self.stream) for part in wire]
        source = self.nvcomp.as_arrays(arrays, cuda_stream=self.stream)
        cc, _ = self.configuration([part.numel() for part in wire])
        encoded = self.codec.encode(source, compression_config=cc)
        native = [encoded[index] for index in range(3)]
        views = [probe.logical_bytes(torch, part)[0] for part in native]
        metadata = layout(tokens, [part.numel() for part in views])
        packed = torch.empty(metadata['bytes'], device=value.device, dtype=torch.uint8)
        for field, part in zip(metadata['fields'], views):
            start, size = field['offset'], field['bytes']
            assert (packed.data_ptr()+start)%16 == 0
            packed[start:start+size].copy_(part)
            tail = (size+15)//16*16-size
            if tail:
                packed[start+size:start+size+tail].zero_()
                self.padding_bytes += tail
        metadata['packed_version'] = packed._version
        self.hold((wire,arrays,source,encoded,native,views))
        self.encoded += 1
        self.bytes += packed.numel()
        return packed, metadata

    def decode(self, torch, packed, metadata, names):
        self.initialize(torch)
        assert metadata['format'] == 'ANS_sign_mantissa_exponent_fields_v1'
        assert packed.is_cuda and packed.device.index == self.device
        assert packed.dtype == torch.uint8 and packed.ndim == 1 and packed.is_contiguous()
        assert packed.data_ptr()%16 == 0
        assert packed.numel() == metadata['bytes'] and packed._version == metadata['packed_version']
        assert names and len(set(names)) == len(names) and set(names) <= dict(FIELDS).keys()
        expected = layout(metadata['tokens'], [field['bytes'] for field in metadata['fields']])
        assert {key:value for key,value in metadata.items() if key != 'packed_version'} == expected
        fields = [next(field for field in metadata['fields'] if field['name']==name) for name in names]
        views = [packed[field['offset']:field['offset']+field['bytes']] for field in fields]
        arrays = [self.nvcomp.as_array(part, cuda_stream=self.stream) for part in views]
        source = self.nvcomp.as_arrays(arrays, cuda_stream=self.stream)
        _, dc = self.configuration([field['values']*2 for field in fields])
        decoded = self.codec.decode(source, data_type='|u1', decompression_config=dc)
        native = [decoded[index] for index in range(len(names))]
        outputs = {name:planes.unpack(torch, probe.logical_bytes(torch, part)[0])
                   for name,part in zip(names,native)}
        assert all(value.numel()==field['values'] for value,field in zip(outputs.values(),fields))
        assert packed._version == metadata['packed_version']
        self.hold((views,arrays,source,decoded,native))
        self.batches += 1
        self.decoded_fields += len(names)
        return outputs

    def close(self):
        assert not self.closed and self.codec is not None
        while self.pending:
            event, refs = self.pending.pop(0)
            event.synchronize()
            del refs
            self.retired_owners += 1
        self.configs.clear()
        self.codec = None
        gc.collect()
        self.allocation_context.__exit__(None,None,None)
        self.closed = True
        assert self.allocation_proof['restored'] and self.allocation_proof['live_requested_bytes'] == 0
        return dict(**self.identity, encoded_records=self.encoded, decoded_fields=self.decoded_fields,
            decode_batches=self.batches, total_encoded_bytes=self.bytes, padding_bytes=self.padding_bytes,
            maximum_pending_owners=self.pending_peak, retired_owners=self.retired_owners,
            backpressure_waits=self.backpressure_waits, all_owners_closed=True,
            native_device_allocator=dict(self.allocation_proof))
