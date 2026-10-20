"""Host-only attribution of the existing inter-update path; no removed training work."""
import json
import time
from types import FunctionType

import small_sft62_gradient_abba as original
from small_sft62_sustained_worker import replace_exact


class Validation(original.Validation):
    def __init__(self):
        super().__init__();self.events=[]

    def mark(self,stage,repetition):
        self.events.append(dict(stage=stage,repetition=repetition,ns=time.perf_counter_ns()))

    def write(self,output,rank):
        super().write(output,rank)
        (output/f'rank{rank}.interstep-gaps.json').write_text(json.dumps(dict(
            rank=rank,events=self.events,scope='Host monotonic marks around original existing calls only. No extra GPU events, NVML queries, fences, copies, parameter or arithmetic changes. Profiling perturbation possible; no performance qualification.'),indent=2)+'\n')


def transform(source):
    return replace_exact(original.transform(source),[
        ('    for repetition in range(args.repeats + 1):\n',
         '    for repetition in range(args.repeats + 1):\n        _gradient_validation.mark("entry",repetition)\n'),
        ('        optimizer.zero_grad(set_to_none=True)\n',
         '        _gradient_validation.mark("before_zero",repetition)\n        optimizer.zero_grad(set_to_none=True)\n'),
        ('        policy.zero_grad(set_to_none=True)\n',
         '        policy.zero_grad(set_to_none=True)\n        _gradient_validation.mark("after_zero",repetition)\n'),
        ('        if world > 1:\n            dist.barrier()\n        torch.cuda.synchronize()\n        torch.cuda.reset_peak_memory_stats()\n',
         '        _gradient_validation.mark("before_barrier",repetition)\n'
         '        if world > 1:\n            dist.barrier()\n'
         '        _gradient_validation.mark("after_barrier",repetition)\n'
         '        torch.cuda.synchronize()\n'
         '        _gradient_validation.mark("after_sync",repetition)\n'
         '        torch.cuda.reset_peak_memory_stats()\n'
         '        _gradient_validation.mark("after_peak_reset",repetition)\n'),
        ('        _abba_start_ns = time.perf_counter_ns()\n',
         '        _gradient_validation.mark("measurement_start",repetition)\n        _abba_start_ns = time.perf_counter_ns()\n'),
        ('        _abba_stop_ns = time.perf_counter_ns()\n',
         '        _abba_stop_ns = time.perf_counter_ns()\n        _gradient_validation.mark("measurement_stop",repetition)\n'),
        ('        (args.output / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "rows": rows}, indent=2) + "\\n")\n',
         '        _gradient_validation.mark("before_row_write",repetition)\n'
         '        (args.output / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "rows": rows}, indent=2) + "\\n")\n'
         '        _gradient_validation.mark("after_row_write",repetition)\n'),
        ('                          "repetition": repetition, "step_seconds": row["step_seconds"], "loss": sum(losses)}), flush=True)\n',
         '                          "repetition": repetition, "step_seconds": row["step_seconds"], "loss": sum(losses)}), flush=True)\n'
         '        _gradient_validation.mark("after_print",repetition)\n')])


runner_source=original.runner_source
install_runner=FunctionType(original.install_runner.__code__,
    {**original.install_runner.__globals__,'Validation':Validation,'transform':transform})
