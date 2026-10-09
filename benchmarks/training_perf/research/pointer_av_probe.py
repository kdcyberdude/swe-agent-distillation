"""Pointer-array AV only: complete packing/GEMM events and sampled accuracy."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pynvml as nvml
import psutil
import torch
from safetensors.torch import load_file, save_file
from contraction_accuracy_probe import assess
from contraction_probe import band, digest, error, real_case, timed


def extension(directory):
    previous_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ.update(MAX_JOBS="2", TORCH_CUDA_ARCH_LIST="8.9", CUDA_HOME="/usr/local/cuda")
    from torch.utils.cpp_extension import load
    directory.mkdir(parents=True, exist_ok=True)
    result = load(name="e2b_pointer_av_research_v1", sources=[str(Path(__file__).with_name("pointer_av.cu"))],
                build_directory=str(directory), extra_cuda_cflags=["-O3", "-lineinfo"],
                extra_cflags=["-O2"], extra_ldflags=["-lcublas"], verbose=False)
    if previous_arch is None:
        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
        os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--proof", type=Path)
    parser.add_argument("--corrected-report", type=Path)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(2)
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
    args.output.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()
    stop, host_peak = threading.Event(), [0]

    def host_monitor():
        while not stop.is_set():
            try:
                host_peak[0] = max(host_peak[0], sum(p.memory_info().rss for p in [process]+process.children(recursive=True) if p.is_running()))
                if host_peak[0] > 12*2**30:
                    os._exit(87)
            except psutil.NoSuchProcess:
                pass
            stop.wait(.05)

    threading.Thread(target=host_monitor, daemon=True).start()
    began = time.perf_counter()
    candidate = extension(args.build)
    if args.compile_only:
        report = {"scope": "CPU-only compilation with explicit SM89 architecture; no CUDA device context requested",
                  "worker": digest(Path(__file__)), "extension_source": digest(Path(__file__).with_name("pointer_av.cu")),
                  "binary": digest(args.build / "e2b_pointer_av_research_v1.so"), "seconds": time.perf_counter()-began,
                  "peak_process_tree_ram_bytes": host_peak[0], "cpu_affinity": sorted(os.sched_getaffinity(0))}
        with (args.output / "compile-receipt.json").open("x") as stream:
            json.dump(report,stream,indent=2)
        stop.set()
        print(json.dumps(report),flush=True)
        return
    uuid = "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c"
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("Only allocated physicalGPU4 is permitted")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(11.25*2**30/torch.cuda.get_device_properties(0).total_memory)
    nvml.nvmlInit()
    handle, peak = nvml.nvmlDeviceGetHandleByUUID(uuid), [0]
    gpu_began = time.perf_counter()

    def gpu_monitor():
        while not stop.is_set():
            peak[0] = max(peak[0],nvml.nvmlDeviceGetMemoryInfo(handle).used)
            if peak[0]>12*2**30 or time.perf_counter()-gpu_began>120:
                os._exit(86)
            stop.wait(.05)

    threading.Thread(target=gpu_monitor,daemon=True).start()
    report = {"scope": "Actual nativeGPU4update2T7402 representedP16 contractions. P32 layout is reconstructed from SAME P16, not original unrounded softmax; all packing/padding/pointer/GEMM costs timed. No dQ/training-quality or isolated system-performance claim",
              "source": [digest(Path(__file__)),digest(Path(__file__).with_name("pointer_av.cu")),digest(args.build/"e2b_pointer_av_research_v1.so")],
              "reference": digest(args.proof), "corrected_report": digest(args.corrected_report),
              "decision": "Reject on reference/operand/geometry inconsistency, any predeclared sampled AV numerical violation, or candidate complete median >= control; otherwise retain component-only improvement for further work"}
    try:
        case = real_case(args.cases)
        del case["dQ"]
        matrix, operand = case["AV"]
        tokens = case["tokens"]
        if tokens != 7402:
            raise ValueError("Only predeclared actualT7402 first case")
        from window_softmax import extension as control_extension
        control = control_extension()
        compact, temporary_values = band(matrix,operand,577,64,"compact")
        del temporary_values
        p32 = compact.float().unsqueeze(0).contiguous()
        del compact
        value = operand[0].unsqueeze(0).unsqueeze(0)
        corrected = json.loads(args.corrected_report.read_text())
        if digest(args.proof)["sha256"] != corrected["operations"]["AV"]["proof"]["sha256"]:
            raise ValueError("Retained FP64 proof file changed")
        rows = corrected["coverage"]["rows"]
        proof = load_file(str(args.proof))
        if not torch.equal(matrix[:,rows].cpu().view(torch.int16),proof["matrix16_selected"].view(torch.int16)) or not torch.equal(operand.cpu().contiguous().view(torch.int16),proof["operand16"].view(torch.int16)):
            raise ValueError("Saved FP64 reference operands no longer apply")

        def reference():
            probability, values = control.pack_av(p32,value,tokens)
            return torch.matmul(probability,values).reshape(8,-1,256)[:,:tokens]

        def pointer():
            return candidate.forward(p32,value,tokens).reshape(8,-1,256)[:,:tokens]

        _, native = timed(reference)
        _, actual = timed(pointer)
        selected = actual[:,rows].cpu()
        report.update(capture_output_check=case["captured_output_reference_check"],
                      control_vs_retained=error(proof["retained_candidate16"],native[:,rows].cpu()),
                      pointer_vs_control=error(native,actual),
                      numerical_budget=assess(proof["reference64"],selected,proof["sum_absolute_products64"],rows))
        save_file({"pointer16_sampled":selected,"control16_sampled":native[:,rows].cpu()},str(args.output/"pointer-av-outputs.safetensors"))
        del native,actual
        timings=[]
        if report["numerical_budget"]["passes_prespecified_component_budget"] and report["control_vs_retained"]["raw_bytes_exact"]:
            for repetition in range(args.repeats):
                for name,function in [("control",reference),("pointer",pointer),("pointer",pointer),("control",reference)]:
                    milliseconds,output=timed(function)
                    timings.append({"repetition":repetition,"implementation":name,"complete_ms":milliseconds})
                    del output
                if repetition == 0 and statistics.median(r["complete_ms"] for r in timings if r["implementation"]=="pointer") > 1.2*statistics.median(r["complete_ms"] for r in timings if r["implementation"]=="control"):
                    report["early_reject"]="Candidate >20% slower complete after firstABBA"
                    break
        report["timings"]=timings
        report["median_complete_ms"]={name:statistics.median(r["complete_ms"] for r in timings if r["implementation"]==name) for name in ["control","pointer"]} if timings else None
        width, blocks=640+tokens%64,(tokens+63)//64
        report["payload_bytes"]={"old_duplicated_value":8*blocks*width*256*2,"new_padded_value":(tokens+64)*256*2,"new_pointer_arrays":3*8*blocks*8,"probability_both":8*blocks*64*width*2}
        report["coverage"]=corrected["coverage"]
        report["evidence"]=case["evidence"]
    finally:
        stop.set()
        nvml.nvmlShutdown()
    report.update(useful_gpu_worker_seconds=time.perf_counter()-gpu_began,peak_nvml_used_bytes=peak[0],peak_host_process_tree_bytes=host_peak[0])
    with (args.output/"pointer-av-probe.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output":str(args.output),"median":report.get("median_complete_ms"),"passes_numerical":report["numerical_budget"]["passes_prespecified_component_budget"]}),flush=True)


if __name__=="__main__":
    main()
