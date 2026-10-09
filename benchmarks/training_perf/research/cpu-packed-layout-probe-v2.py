"""Bounded CPU-only cost screen for actual checkpoint packed-input layout reuse."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import struct
import time
import threading

STARTED = time.monotonic()
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors"
HEADER_SHA = "0392b8c3545a7c76e89e79aff4e82be9c4327a07ec21d40c66e5b5405eb2adcd"
LAYER_LIMIT = 306561024
RSS_LIMIT = 2*1024**3
guard_failed = threading.Event()
guard_stop = threading.Event()
cache, cache_layer, cache_bytes = {}, None, 0


class BudgetStop(RuntimeError):
    pass


def rss():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Linux RSS measurement unavailable")


def guardian():
    while not guard_stop.wait(.01):
        if rss() > RSS_LIMIT or time.monotonic()-STARTED >= 55:
            guard_failed.set()
            return


def bound(projected_allocation=0):
    if guard_failed.is_set():
        raise BudgetStop('Outer RSS/wall guardian stopped the bounded CPU probe')
    if time.monotonic() - STARTED >= 55:
        raise BudgetStop("55-second internal wall budget reached")
    if rss() + projected_allocation + 16*1024**2 > RSS_LIMIT:
        raise BudgetStop("Conservative projected2GiB RSS budget unfit before allocation")
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > RSS_LIMIT:
        raise BudgetStop("Observed RSS exceeded2GiB")


def checkpoint_stat():
    s = CHECKPOINT.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]


def pipeline(arrays, stems):
    # RSS checks bracket rather than enter the timed CPU construction interval.
    expected = sum(arrays[s][0].numel()*arrays[s][0].element_size() for s in stems)*9//8
    bound(2*expected)
    begin = time.perf_counter()
    q = torch.cat([arrays[s][0] for s in stems],dim=0)
    scales = torch.cat([arrays[s][1] for s in stems],dim=0)
    q_layout = q.t().contiguous()
    scale_layout = scales.t().contiguous()
    del q,scales
    seconds = time.perf_counter()-begin
    bound()
    return (q_layout,scale_layout),seconds


def tensor_sha(tensor):
    digest = hashlib.sha256()
    view = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
    for start in range(0,len(view),1024*1024):
        digest.update(view[start:start+1024*1024])
    return digest.hexdigest()


def group(layer,name,stems,header):
    global cache_layer,cache_bytes
    if layer != cache_layer:
        cache.clear()
        cache_layer,cache_bytes = layer,0
    n = sum(header[s+".weight_packed"]["shape"][0] for s in stems)
    k = header[stems[0]+".weight_packed"]["shape"][1]*8
    expected = n*k//2 + n*k//16
    if cache_bytes + expected > LAYER_LIMIT:
        raise BudgetStop("One-current-layer CPU layout budget unfit")
    stat = checkpoint_stat()
    key = (tuple(stat),tuple(stems),n,k,layer)
    with safe_open(str(CHECKPOINT),framework="pt",device="cpu") as reader:
        arrays = {s:(reader.get_tensor(s+".weight_packed"),reader.get_tensor(s+".weight_scale")) for s in set(stems)}
        for q,scales in arrays.values():
            assert q.dtype == torch.int32 and scales.dtype == torch.bfloat16
        begin = time.perf_counter()
        cached,cold = pipeline(arrays,stems)
        cold_with_checks = time.perf_counter()-begin
        assert sum(t.numel()*t.element_size() for t in cached)==expected
        cache[key] = cached
        cache_bytes += expected
        pointers = [t.data_ptr() for t in cached]
        samples = []
        for cycle in range(6):
            for method in ("fresh","reuse","reuse","fresh"):
                bound()
                begin = time.perf_counter()
                if method=="fresh":
                    value,seconds = pipeline(arrays,stems)
                else:
                    value = cache[key]
                    seconds = time.perf_counter()-begin
                wall_with_checks = time.perf_counter()-begin
                # Validation reads and budget/stat checks are outside timed operation.
                assert all(torch.equal(a.view(torch.uint8),b.view(torch.uint8)) for a,b in zip(value,cached))
                assert [t.data_ptr() for t in cached]==pointers
                samples.append({"cycle":cycle,"method":method,"seconds":seconds,"wall_with_checks_seconds":wall_with_checks})
                del value
        assert checkpoint_stat()==stat
        bounds = {"current_layer":cache_layer,"current_layer_cache_bytes":cache_bytes,
                  "RSS_bytes":rss(),"peak_RSS_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
        result = {"layer":layer,"group":name,"stems":stems,"N":n,"K":k,"layout_bytes":expected,
            "layout_shapes":[list(t.shape) for t in cached],"layout_strides":[list(t.stride()) for t in cached],
            "layout_sha256":[tensor_sha(t) for t in cached],"cached_bytes_equal_every_fresh":True,
            "cold_layout_cache_fill_seconds":cold,"cold_fill_with_checks_seconds":cold_with_checks,"warm_ABBA_samples":samples,
            "fresh_warm_median_seconds":statistics.median(s["seconds"] for s in samples if s["method"]=="fresh"),
            "reuse_median_seconds":statistics.median(s["seconds"] for s in samples if s["method"]=="reuse"),
            "fill_plus_12_reuses_amortized_seconds":(cold+sum(s["seconds"] for s in samples if s["method"]=="reuse"))/13,
            "bounds":bounds}
        del arrays
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if not {24,25,26,27}<=os.sched_getaffinity(0):
        raise RuntimeError("Required disjoint CPU affinity24–27 unavailable")
    os.sched_setaffinity(0,{24,25,26,27})
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    stat=checkpoint_stat()
    with CHECKPOINT.open("rb") as stream:
        size=struct.unpack("<Q",stream.read(8))[0]
        header_bytes=stream.read(size)
    assert hashlib.sha256(header_bytes).hexdigest()==HEADER_SHA and stat[2]==23265352448
    header=json.loads(header_bytes)
    specs=[]
    for layer,names in [(0,["gate_up","down"]),(5,["qkv"])]:
        prefix=f"model.language_model.layers.{layer}."
        for name in names:
            if name=="qkv":
                q,k,v=[prefix+"self_attn."+s+"_proj" for s in ("q","k","v")]
                stems=[q,k,v if v+".weight_packed" in header else k]
            else:
                stems=[prefix+"mlp."+s+"_proj" for s in (["gate","up"] if name=="gate_up" else ["down"])]
            specs.append((layer,name,stems))
    reports=[]
    guard_thread=threading.Thread(target=guardian,daemon=True)
    guard_thread.start()
    status,error="PASS",None
    try:
        for layer,name,stems in specs:
            reports.append(group(layer,name,stems,header))
    except BudgetStop as exc:
        status,error="budget_unfit",str(exc)
    guard_stop.set()
    guard_thread.join(timeout=1)
    assert checkpoint_stat()==stat and not torch.cuda.is_initialized()
    report={"schema":"cpu_packed_layout_probe_v2","status":status,"error":error,
        "CPU_affinity":sorted(os.sched_getaffinity(0)),"math_threads":4,"interop_threads":1,
        "CUDA_initialized":False,"checkpoint":str(CHECKPOINT),"checkpoint_stat":stat,"checkpoint_header_sha256":HEADER_SHA,
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"wall_seconds":time.monotonic()-STARTED,
        "peak_RSS_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,"RSS_limit_bytes":RSS_LIMIT,
        "one_current_layer_limit_bytes":LAYER_LIMIT,"groups":reports,
        "previous_probe":{"path":str(Path(__file__).with_name("cpu-packed-layout-probe-v1.json")),"sha256":hashlib.sha256(Path(__file__).with_name("cpu-packed-layout-probe-v1.json").read_bytes()).hexdigest(),"scope":"Prior1GiB projected-budget stop retained; completed localQKV not rerun."},
        "limitations":["Cache-cold means no transformed layout; storage/page cache may already be warm.",
            "CPU construction interval excludes RSS checks; raw wall_with_checks is retained separately. Exact-content/checkpoint validation is outside timing.",
            "Current sampled model-independent CPU cost is not measured whole-SFT savings.",
            "Caching layouts does not reduce HtoD payload or GPU repack; mandatory GPU releases remain unchanged.",
            "Projected RSS guard is conservative and can stop before an allocation that might reuse charged free heap pages."]}
    with args.output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(args.output.resolve())


if __name__=="__main__":
    main()
