"""Bounded CPU/NVTX observation around unchanged CURRENT backward calls."""
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import threading
import time

FIRST, LAST = 2, 3
FUNCTIONS = {"copy_dense_operand", "stage_dense_operand", "shared_native_prepared",
             "shared_native_forward", "selected_logprobs", "episode_segment_loss", "paper_segment_loss"}


@contextmanager
def detailed_cpu_ranges(torch, counts, cpu):
    previous = sys.getprofile()
    previous_threads = threading.getprofile()
    if previous is not None or previous_threads is not None:
        raise RuntimeError("An existing Python profiler must be preserved; do not replace it")
    active = {}

    def observe(frame, event, arg):
        code = frame.f_code
        if code.co_name not in FUNCTIONS or "/grpo_workstation_lab/adapters/" not in code.co_filename:
            return
        key = (threading.get_ident(), id(frame))
        if event == "call":
            spec = frame.f_locals.get("spec")
            if not cpu["done"] and cpu.get("key") is None and code.co_name == "shared_native_forward" and isinstance(spec, dict) and ".mlp." in spec.get("stem", ""):
                cpu["key"] = key
                cpu["label"] = "gpu_setup_cpu_slice|rank=" + os.environ["RANK"]
                cpu["stem"] = spec["stem"]
                cpu["profiler"] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                    record_shapes=False, profile_memory=False, with_stack=False)
                cpu["profiler"].start()
                torch.cuda.nvtx.range_push(cpu["label"])
                cpu["record"] = torch.profiler.record_function(cpu["label"])
                cpu["record"].__enter__()
            label = "gpu_setup_detail|function=" + code.co_name
            weight = frame.f_locals.get("weight")
            if weight is not None:
                label += "|bytes=" + str(weight.numel() * weight.element_size()) + "|origin=" + weight.device.type
            if isinstance(spec, dict):
                label += "|stem=" + str(spec.get("stem", ""))
            torch.cuda.nvtx.range_push(label)
            record = torch.profiler.record_function(label)
            record.__enter__()
            active[key] = record
            counts[code.co_name] += 1
        elif event == "return" and key in active:
            active.pop(key).__exit__(None, None, None)
            torch.cuda.nvtx.range_pop()
            if key == cpu.get("key") and not cpu["done"]:
                cpu.pop("record").__exit__(None, None, None)
                torch.cuda.nvtx.range_pop()
                profiler = cpu.pop("profiler")
                profiler.stop()
                profiler.export_chrome_trace(str(cpu["trace"]))
                cpu["top"] = [{"name": item.key, "calls": item.count, "self_cpu_us": item.self_cpu_time_total,
                               "total_cpu_us": item.cpu_time_total} for item in sorted(profiler.key_averages(),
                               key=lambda item: item.self_cpu_time_total, reverse=True)[:60]]
                cpu["done"] = True

    threading.setprofile_all_threads(observe)
    try:
        yield
    finally:
        threading.setprofile_all_threads(None)
        sys.setprofile(previous)
        threading.setprofile(previous_threads)
        if "profiler" in cpu:
            cpu.pop("profiler").stop()
        if active:
            raise RuntimeError("A selected Python profiling range did not close")


def install(runtime):
    original = runtime.CurrentRuntime.backward

    def backward(self, policy, rollout, segment, advantage, device):
        current = self.rounds + 1
        if current < FIRST or current > LAST:
            return original(self, policy, rollout, segment, advantage, device)
        torch = self.namespace["torch"]
        tokens = len(segment.input_ids)
        label = f"gpu_setup_current|rank={os.environ['RANK']}|round={current}|tokens={tokens}"
        if current == FIRST:
            self._deep_output = Path(self.manifest["resource_request"]["artifact_root"]) / "deep-profile"
            self._deep_counts = Counter()
            self._deep_rounds = []
            self._deep_cpu = {"done": False, "trace": self._deep_output / f"cpu-rank{os.environ['RANK']}.json"}
            torch.cuda.profiler.start()
            torch.cuda.nvtx.mark("gpu_setup_current|capture_start")
        started = time.perf_counter()
        torch.cuda.nvtx.range_push(label)
        try:
            with detailed_cpu_ranges(torch, self._deep_counts, self._deep_cpu):
                result = original(self, policy, rollout, segment, advantage, device)
        except BaseException:
            torch.cuda.profiler.stop()
            raise
        finally:
            torch.cuda.nvtx.range_pop()
        self._deep_rounds.append({"round": current, "tokens": tokens,
                                  "host_call_seconds": time.perf_counter() - started})
        if current == LAST:
            torch.cuda.nvtx.mark("gpu_setup_current|capture_stop")
            torch.cuda.profiler.stop()
            rank = int(os.environ["RANK"])
            if not self._deep_cpu["done"]:
                raise RuntimeError("The selected native MLP CPU profiling slice was not observed")
            receipt = {"status": "bounded_profile_complete_full_training_continues", "rank": rank,
                       "worker_pid": os.getpid(), "invocation_id": os.environ["INVOCATION_ID"],
                       "torch_version": torch.__version__, "allocator": torch.cuda.memory.get_allocator_backend(),
                       "activities": ["CPU"], "cpu_hardware_sampling": False, "pytorch_python_stack_sampling": False,
                       "rounds": self._deep_rounds, "selected_python_calls": dict(self._deep_counts),
                       "cpu_trace": str(self._deep_cpu["trace"]), "top_cpu_operations": self._deep_cpu["top"],
                       "cpu_trace_scope": "One first shared_native_forward MLP call; not the whole rounds",
                       "cpu_slice_label": self._deep_cpu["label"], "cpu_slice_stem": self._deep_cpu["stem"],
                       "scope": "Actual CURRENT rounds2–3; tracing overhead included; not an unprofiled speed result"}
            (self._deep_output / f"capture-rank{rank}.json").open("x").write(json.dumps(receipt, indent=2) + "\n")
        return result

    runtime.CurrentRuntime.backward = backward
