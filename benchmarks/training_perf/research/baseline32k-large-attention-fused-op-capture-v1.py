"""Default-off capture of native packed operands; original arithmetic continues.

The two captures are warmup diagnostics, outside controlled performance scope.
No extra full-Q32/model tensor is retained. CPU copies are solely durable test
fixtures; they are not a proposed training or GPU communication path.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import ModuleType

HERE = Path(__file__).resolve().parent
TARGET = dict(rank=2, layer_idx=59, query_head_start=24, groups=8, dim=512,
    actual_tokens=32212, repetition=0, maximum_payload_bytes=1024**3,
    disk_headroom_bytes=8*1024**3, maximum_extra_host_bytes=256*1024**2,
    producer_timeout_seconds=30, full_query_tile=True, natural_tail=True,
    numerical_qualified=False, capture_timing_qualified=False)
CORE_HOOK_BEFORE = "                groupk,groupv = None,None\n"
CORE_HOOK_AFTER = '''                _capture_KV(ds_high,ds_low,p_high,p_low,qheads,inheads,
                    start,end,kstart,head,total,dim,groups,window)
                groupk,groupv = None,None
'''


def impl():
    path = HERE / "baseline32k-large-attention-fused-op-candidate-v1.py"
    spec = importlib.util.spec_from_file_location("private_capture_native_source",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources():
    core, pointwise, provider = impl().native().sources()
    if hashlib.sha256(core.encode()).hexdigest() != impl().CORE_SHA or core.count(CORE_HOOK_BEFORE) != 1:
        raise ValueError("Exact current native VJP capture seam")
    changed = core.replace(CORE_HOOK_BEFORE,CORE_HOOK_AFTER,1)
    if changed.replace(CORE_HOOK_AFTER,CORE_HOOK_BEFORE,1) != core:
        raise ValueError("Whole native capture inverse")
    return changed, pointwise, provider


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1024**2),b""):
            digest.update(block)
    return digest.hexdigest()


class Capture:
    def __init__(self, plan, output, rank, *, enabled=False):
        if not enabled or plan.get("fixture_capture") != TARGET:
            raise ValueError("Exact root-admitted diagnostic capture required")
        self.plan, self.output, self.rank = plan, Path(output), rank
        self.layer_idx = None
        self.torch = None
        self.records = []
        self.payload_bytes = 0
        self.started = None
        if rank == TARGET["rank"]:
            self.output.mkdir()
            if shutil.disk_usage(self.output).free < TARGET["disk_headroom_bytes"] or sys.byteorder != "little":
                raise ValueError("Eight-GiB disk headroom/little-endian BF16 fixture representation")

    @contextmanager
    def layer(self, layer_idx):
        if type(layer_idx) is not int or not 0 <= layer_idx < 60 or self.layer_idx is not None:
            raise ValueError("Actual native decoder layer identity")
        self.layer_idx = layer_idx
        try:
            yield
        finally:
            self.layer_idx = None

    def create(self, torch):
        self.torch = torch
        core, pointwise, provider = sources()
        namespace = {}
        exec(compile(pointwise,__file__+":native_geometry","exec"),namespace)
        module = ModuleType("private_native_attention_capture")
        module.__dict__.update(_capture_KV=self.capture,
            _fused_pack=namespace["_pointwise"](torch,provider._bind_kernel()))
        exec(compile(core,__file__+":native_core","exec"),module.__dict__)
        return provider._load("fill").create(torch,module.create(torch,enabled=True),enabled=True)

    def capture(self, dh,dl,ph,pl,q,g,start,end,kstart,head,total,dim,groups,window):
        if (self.rank != TARGET["rank"] or self.layer_idx != TARGET["layer_idx"] or
                head != TARGET["query_head_start"] or window is not None or len(self.records) == 2):
            return
        tail_start = total//256*256
        if start not in (tail_start,tail_start-256):
            return
        if (total != TARGET["actual_tokens"] or total%256 == 0 or kstart != 0 or
                groups != 8 or dim != 512 or end != min(start+256,total)):
            raise ValueError("Actual full query256 and natural tail at the admitted global T")
        label = "tail" if end == total else "full256"
        if any(record["label"] == label for record in self.records):
            raise ValueError("One original warmup VJP per selected fixture")
        if self.started is None:
            self.started = time.monotonic()
        rows = end-start
        operands = dict(ds_high=dh,ds_low=dl,p_high=ph,p_low=pl,q=q,incoming=g)
        tensors = {}
        for name,tensor in operands.items():
            expected = (8,rows,end) if name not in ("q","incoming") else (8,rows,512)
            if (tuple(tensor.shape) != expected or tensor.dtype != self.torch.bfloat16 or
                    tensor.device.type != "cuda" or any(s <= 0 for s in tensor.stride()) or
                    (name not in ("q","incoming") and not tensor.is_contiguous())):
                raise ValueError("Original packed/represented BF16 operand; no implicit GPU repacking")
            nbytes = tensor.numel()*tensor.element_size()
            storage_bytes = (1+sum((n-1)*s for n,s in zip(tensor.shape,tensor.stride())))*tensor.element_size()
            host_bound = nbytes if tensor.is_contiguous() else storage_bytes+nbytes
            if host_bound > TARGET["maximum_extra_host_bytes"] or self.payload_bytes+nbytes > TARGET["maximum_payload_bytes"]:
                raise MemoryError("Declared fixture/one-plane copy budget")
            path = self.output/(label+"."+name+".bf16")
            # A single bounded CPU plane; no extra GPU clone or NumPy conversion
            # of BF16 values. The uint8 view preserves represented bits exactly.
            cpu = tensor.detach().to(device="cpu").contiguous()
            with path.open("xb") as handle:
                cpu.view(self.torch.uint8).numpy().tofile(handle)
                handle.flush()
                os.fsync(handle.fileno())
            del cpu
            if path.stat().st_size != nbytes:
                raise IOError("Complete represented fixture payload")
            self.payload_bytes += nbytes
            tensors[name] = dict(path=str(path.resolve()),sha256=sha(path),bytes=nbytes,
                shape=list(expected),dtype="BF16",byte_order="little",original_device=str(tensor.device),
                original_strides=list(tensor.stride()),GPU_repacking=False)
            if time.monotonic()-self.started > TARGET["producer_timeout_seconds"]:
                raise TimeoutError("Bounded fixture producer")
        self.records.append(dict(label=label,query_start=start,query_end=end,key_start=kstart,key_end=end,
            total_tokens=total,layer_idx=self.layer_idx,query_head_range=[head,head+8],KV_head=head//8,
            query_scale=1.0,window=None,groups=8,dim=512,actual_original_VJP=True,
            incoming_provenance="Original real masked-loss warmup backward before Adam; no replacement incoming gradient.",
            tensors=tensors))
        if len(self.records) == 2:
            manifest = dict(schema="baseline32k_large_native_packed_KV_fixture_v1",
                rank=self.rank,GPU_UUID=self.plan["GPU_UUIDs"][self.rank],PID=os.getpid(),
                root_attempt=self.plan["root_admission"]["attempt_id"],target=TARGET,
                checkpoint_identity=self.plan["checkpoint_identity"],input_source=self.plan["inputs"],
                input_source_sha256=self.plan["source_sha256"][self.plan["inputs"]],
                source_sha256=self.plan["source_sha256"],records=self.records,payload_bytes=self.payload_bytes,
                producer_seconds=time.monotonic()-self.started,original_arithmetic_changed=False,
                native_warmup_reset_and_drain_must_complete=True,numerical_qualified=False,
                performance_qualified=False,full_weight_byte_hash_unknown=self.plan["checkpoint_identity"].get("full_sha256") is None)
            with (self.output/"manifest.json").open("x") as handle:
                json.dump(manifest,handle,separators=(",",":"));handle.write("\n")


def bind_attention(original, capture):
    source = inspect.getsource(original)
    seams = [
        ("core = candidate.create(torch, enabled=True)","core = _capture.create(torch)"),
        ("def forward(ctx, q, k, v, window):","def forward(ctx, q, k, v, window, layer_idx):"),
        ("            ctx.window = window\n","            ctx.window = window\n            ctx.layer_idx = layer_idx\n"),
        ("            with strict('backward', ctx.window):\n                gradients = core.vjp(q, k, v, incoming, ctx.window)",
         "            with strict('backward', ctx.window):\n                with _capture.layer(ctx.layer_idx):\n                    gradients = core.vjp(q, k, v, incoming, ctx.window)"),
        ("return (*gradients, None)","return (*gradients, None, None)"),
        ("        return Centered.apply(query, key, value, window), None",
         "        require(type(module.layer_idx) is int and 0 <= module.layer_idx < 60, 'Original decoder layer index')\n        return Centered.apply(query, key, value, window, module.layer_idx), None"),
    ]
    changed = source
    for old,new in seams:
        if changed.count(old) != 1:
            raise ValueError("One exact original attention metadata seam")
        changed = changed.replace(old,new,1)
    inverse = changed
    for old,new in reversed(seams):
        inverse = inverse.replace(new,old,1)
    if inverse != source:
        raise ValueError("Whole original binding inverse")
    namespace = dict(inspect.unwrap(original).__globals__,_capture=capture)
    exec(compile(changed,__file__+":actual_native_binding","exec"),namespace)
    return namespace[original.__name__]


if __name__ == "__main__":
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"capture_not_executed":true}')
