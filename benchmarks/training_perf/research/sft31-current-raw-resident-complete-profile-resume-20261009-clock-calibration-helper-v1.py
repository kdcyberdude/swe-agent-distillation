"""Held runtime helper; imported stdlib-only, no CUDA/CUPTI calls on import.
Use only inside an already admitted existing per-rank CUDA profiler process.
"""
import ctypes
import os
from pathlib import Path
import time

EXPECTED_TORCH_GIT = "cf30153c4c131c8164ee7798e5022d810682e2cb"
EXPECTED_CUPTI_VERSION = 130001


def clock_sample(timestamp):
    """Bracket one CUPTI timestamp; report raw clocks and offset intervals."""
    m0=time.monotonic_ns();r0=time.time_ns()
    stamp=timestamp()
    r1=time.time_ns();m1=time.monotonic_ns()
    result={"monotonic_before_ns":m0,"monotonic_after_ns":m1,"realtime_before_ns":r0,"realtime_after_ns":r1,"CUPTI_timestamp_ns":stamp}
    if stamp is not None and m1>=m0 and r1>=r0:
        result.update(monotonic_minus_CUPTI_ns=[m0-stamp,m1-stamp],realtime_minus_CUPTI_ns=[r0-stamp,r1-stamp],realtime_minus_monotonic_ns=[r0-m1,r1-m0])
    else:result["offsets_unknown"]=True
    return result


def loaded_cupti():
    """Resolve only one already mapped library; never load an alternate CUPTI."""
    with Path("/proc/self/maps").open() as stream:
        text=stream.read(1024*1024+1)
    if len(text)>1024*1024:return None,{"unknown":"maps exceeds 1MiB metadata cap"}
    paths=set()
    for line in text.splitlines():
        fields=line.split(None,5)
        if len(fields)==6 and Path(fields[5]).name.startswith("libcupti.so") and not fields[5].endswith(" (deleted)"):
            paths.add(str(Path(fields[5]).resolve()))
    if len(paths)!=1:return None,{"unknown":"missing or ambiguous already mapped libcupti","mapped_paths":sorted(paths)}
    path=paths.pop()
    if not hasattr(os,"RTLD_NOLOAD"):return None,{"unknown":"RTLD_NOLOAD unavailable","path":path}
    try:
        library=ctypes.CDLL(path,mode=os.RTLD_NOLOAD|os.RTLD_LOCAL|os.RTLD_NOW)
        version=library.cuptiGetVersion;version.argtypes=[ctypes.POINTER(ctypes.c_uint32)];version.restype=ctypes.c_int
        gettimestamp=library.cuptiGetTimestamp;gettimestamp.argtypes=[ctypes.POINTER(ctypes.c_uint64)];gettimestamp.restype=ctypes.c_int
        value=ctypes.c_uint32();code=version(ctypes.byref(value))
        stat=Path(path).stat()
        descriptor={"path":path,"stat":[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns],"API_version":value.value,"version_result":code,"load_mode":"existing mapping only; RTLD_NOLOAD|LOCAL|NOW"}
        if code!=0 or value.value!=EXPECTED_CUPTI_VERSION:
            descriptor["unknown"]="loaded API version is not the source-reviewed expected 130001";return None,descriptor
        def timestamp():
            current=ctypes.c_uint64();result=gettimestamp(ctypes.byref(current))
            if result!=0:return None
            return current.value
        return timestamp,descriptor
    except (AttributeError,OSError) as error:
        return None,{"unknown":type(error).__name__,"path":path}


class Calibration:
    """Two sentinel brackets OUTSIDE complete_update, INSIDE the same profiler."""
    def __init__(self,torch,rank,expected_UUID):
        if not torch.cuda.is_initialized() or torch.cuda.current_device()!=rank:
            raise RuntimeError("Existing admitted rank CUDA context required")
        if torch.version.git_version!=EXPECTED_TORCH_GIT:
            raise RuntimeError("Pinned original Torch required")
        props=torch.cuda.get_device_properties(rank)
        if "GPU-"+str(props.uuid).removeprefix("GPU-")!=expected_UUID:
            raise RuntimeError("Actual leased UUID required")
        self.torch,self.rank=torch,rank
        self.stream=torch.cuda.current_stream(rank)
        self.scratch=torch.empty(256,dtype=torch.float32,device=rank)
        self.start=torch.cuda.Event(enable_timing=True);self.end=torch.cuda.Event(enable_timing=True)
        self.calls=[]
        self.metadata={"rank":rank,"UUID":expected_UUID,"capability":[props.major,props.minor],"Torch_git":torch.version.git_version,"Torch_CUDA":torch.version.cuda,"boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),"CUDA_stream_handle":self.stream.cuda_stream,"sentinel_dtype":"FP32","sentinel_elements":256,"new_FP64_operations":False,"GPU_clock_calibration_qualified":False}

    def sentinel(self,update,side):
        if update not in (1,2) or side not in ("before","after") or len(self.calls)>=4:
            raise RuntimeError("Exactly two before/after sentinel pairs allowed")
        timestamp,descriptor=loaded_cupti()
        record={"label":f"SFT31/calibration/rank{self.rank}/update{update}/{side}","CUPTI_library":descriptor,"before":clock_sample(timestamp if timestamp else lambda:None)}
        with self.torch.profiler.record_function(record["label"]):
            self.start.record(self.stream)
            self.scratch.add_(1.0)
            self.end.record(self.stream)
            self.end.synchronize()
            record["same_stream_CUDA_event_elapsed_ms"]=self.start.elapsed_time(self.end)
        record["after"]=clock_sample(timestamp if timestamp else lambda:None)
        record["event_scope"]="start event -> existing-stream 256-element FP32 add -> end event; completed before after timestamp; sentinel outside useful update"
        self.calls.append(record)
        return record

    def close(self):
        del self.scratch,self.start,self.end
        return {**self.metadata,"sentinels":self.calls,"added_event_synchronizations":len(self.calls),"offset_drift_trace_validation":"unknown until bounded CPU trace join; no automatic qualification"}
