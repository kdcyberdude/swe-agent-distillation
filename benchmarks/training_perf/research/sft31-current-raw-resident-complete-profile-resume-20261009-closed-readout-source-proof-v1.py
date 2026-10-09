"""Tiny synthetic JSON only; no actual trace/framework/GPU/tensor payload."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-raw-resident-complete-profile-resume-20261009-"
spec=importlib.util.spec_from_file_location("held_raw_profile_cpu_reader",HERE/(PREFIX+"closed-readout-reader-v1.py"));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def main():
    checks=[]
    def check(name,value):m.require(value,name);checks.append(name)
    source,changes=m.parser_source();inverse=source
    for before,after in reversed(changes):
        check("unique inverse seam "+str(len(checks)),inverse.count(after)==1);inverse=inverse.replace(after,before,1)
    old=m.small(m.OLD).decode();old=old[:old.index("\ndef main():")]
    check("whole retained compact parser inverse",inverse==old)
    check("C parser is runtime only and no framework imported",not any(x in sys.modules for x in ("torch","triton","pynvml","safetensors","ijson")))
    def event(cat,name,start,duration,args=None,pid=10,tid=10):return {"ph":"X","cat":cat,"name":name,"ts":start,"dur":duration,"pid":pid,"tid":tid,"args":args or {}}
    events=[event("user_annotation","SFT31/complete_update",0,1000000)]
    for i,name in enumerate(("SFT/forward","SFT/backward","SFT31/gradient_validation_clip","SFT31/norm_all_reduce","SFT/optimizer","SFT31/final_sync")):events.append(event("user_annotation",name,i*150000,150000))
    events.extend([event("user_annotation","SFT31/critical/rank0/update1/forward/call0/_native_forward/native._native_forward",40000,30000),event("cuda_runtime","cudaLaunchKernel",50000,1000,{"correlation":1}),event("kernel","BF16_compute",100000,200000,{"correlation":1,"grid":[1,2,3],"block":[32,4,1],"device":0,"stream":7},pid=0),event("kernel","other_compute",200000,200000,{"correlation":2},pid=0),event("kernel","nccl_kernel",300000,200000,{"correlation":3},pid=0),event("gpu_memcpy","Memcpy HtoD",450000,150000,{"bytes":1024},pid=0)])
    with tempfile.TemporaryDirectory(prefix=PREFIX+"tiny-",dir=HERE) as tmp:
        d=Path(tmp);trace=d/"rank0.update1.trace.json";payload=json.dumps({"schemaVersion":1,"traceEvents":events,"baseTimeNanoseconds":1791564169000000000,"deviceProperties":[{"grid":[1,2]}]}).encode();trace.write_bytes(payload)
        (d/"rank0.boot.json").write_text('{"pid":10}')
        parser=m.Trace(trace);actual=list(parser)
        check("C streaming events and singlepass hash exact",actual==events and parser.sha256==hashlib.sha256(payload).hexdigest())
        check("bounded header and footer metadata exact",parser.meta=={"schemaVersion":1,"traceEvents":[],"baseTimeNanoseconds":1791564169000000000,"deviceProperties":[{"grid":[1,2]}]})
        scope=m.lifted();scope["ART"]=d;row=scope["recover"](0,1)
        check("compute union excludes double count",abs(row["GPU_compute_union_seconds"]-.3)<1e-12)
        check("GPU busy and idle are wallinterval unions",abs(row["GPU_busy_union_seconds"]-.5)<1e-12 and abs(row["GPU_idle_union_seconds"]-.5)<1e-12)
        check("one unique launch and explicit unmatched launches",row["correlation_counts"]["unique_runtime_correlation_events"]==1 and row["correlation_unknown_counts"]["missing_or_ambiguous_launch"]==3)
        check("actual rank update label plus grid descriptor",row["source_label_count"]==1 and any(v["descriptor"].get("grid")==[1,2,3] for v in row["actual_kernel_launch_descriptors"]))
        trace.write_bytes(payload[:-1]);failed=False
        try:list(m.Trace(trace))
        except ValueError:failed=True
        check("truncated trace rejected",failed)
    check("no framework GPU imported after tiny C test",not any(x in sys.modules for x in ("torch","triton","pynvml","safetensors")))
    result={"status":"PASS_SOURCE_INVERSE_C_STREAM_TINY_UNION_CORRELATION_FAILURE_CHECKS","checks":checks,"actual_trace_reads":0,"framework_GPU_tensor_payload_calls":0,"GPU_clock_calibration_qualified":False}
    (HERE/(PREFIX+"closed-readout-source-proof-v1.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"checks":len(checks)}))

if __name__=="__main__":main()
