"""Diagnostic balanced hash-on/off blocks within one unchanged training trajectory."""
import json
import random
from types import FunctionType

import small_sft62_gradient_sampling as original
from small_sft62_sustained_worker import replace_exact

_rng=random.Random(180)
PATTERN=tuple(_rng.getrandbits(1) for _ in range(7))


def sampled(repetition):
    if repetition<5:return True
    block,position=divmod(repetition-5,4)
    return position in ((0,3) if PATTERN[block]==0 else (1,2))


class Validation(original.Validation):
    __call__=FunctionType(original.Validation.__call__.__code__,
        {**original.Validation.__call__.__globals__,'sampled':sampled})

    def write(self,output,rank):
        (output/f'rank{rank}.gradient-ABBA.json').write_text(json.dumps(dict(
            passed=self.passed,calls=self.calls,audited_gradients=self.audited_gradients,
            logged_repetitions=self.logged_repetitions,unhashed_calls=self.unhashed_calls,
            seed=180,pattern=PATTERN,
            scope='Performance diagnostic only: one warmup plus32unchanged native Adam updates, first4preconditioning, then7randomized ABBA/BAAB blocks. Same exact native finite/FP64 norm/activeA/clip/Adam, only original diagnostic SHA256 on/off. No graph/device buffers. Hash isnull when off. Two host monotonic marks per update include inter-update checks/barriers in start-to-start intervals. Not a600MFU or quality claim.'),indent=2)+'\n')


def transform(source):
    return replace_exact(original.transform(source),[
        ('        start = energy.snapshot()\n',
         '        _abba_start_ns = time.perf_counter_ns()\n        start = energy.snapshot()\n'),
        ('        stop = energy.snapshot()\n',
         '        stop = energy.snapshot()\n        _abba_stop_ns = time.perf_counter_ns()\n'),
        ('               "started_utc": step_started_utc,',
         '               "_abba_start_ns": _abba_start_ns, "_abba_stop_ns": _abba_stop_ns,\n               "started_utc": step_started_utc,')])


runner_source=original.runner_source
install_runner=FunctionType(original.install_runner.__code__,
    {**original.install_runner.__globals__,'Validation':Validation,'transform':transform})
