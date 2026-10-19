"""Exercise native graph-stat aggregation on CPU without importing vLLM/Torch."""
import ast
import __future__
from collections import Counter
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
from types import SimpleNamespace as NS
from typing import Any, Callable

BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_graph_metrics_v502_cache'
logger = NS(info=lambda *args, **kwargs: None)


def load(path, names):
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(path), 'exec', flags=__future__.annotations.compiler_flag), globals())


if __name__ == '__main__':
    signal.alarm(15)
    resource.setrlimit(resource.RLIMIT_AS, (256*2**20, 256*2**20))
    os.sched_setaffinity(0, {26})
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    native = PREP/'compilation/cuda_graph.py'
    utils = BASE/'preparation/native_sampling_v460/native_cudagraph_utils.py'
    load(native, ['CUDAGraphStat', 'CUDAGraphLogging'])
    load(utils, ['make_cudagraph_stats'])
    full = make_cudagraph_stats(NS(num_tokens=640, cg_mode='FULL'), 520)
    piecewise = make_cudagraph_stats(NS(num_tokens=4096, cg_mode='PIECEWISE'), 4000)
    eager = make_cudagraph_stats(NS(num_tokens=600, cg_mode='NONE'), 600)
    assert dataclasses.asdict(full) == dict(num_unpadded_tokens=520, num_padded_tokens=640,
                                         num_paddings=120, runtime_mode='FULL')
    sink = CUDAGraphLogging('FULL_AND_PIECEWISE', [512, 640])
    for stat in [full, full, piecewise, eager, full, piecewise]:
        sink.observe(stat)
    assert Counter(sink.stats) == {full: 3, piecewise: 2, eager: 1}
    output = []
    sink.log(log_fn=output.append)
    assert len(output) == 1 and not sink.stats
    sink.log(log_fn=output.append)
    assert len(output) == 1
    sources = [native, utils, PREP/'config/observability.py', PREP/'v1/metrics/loggers.py',
        PREP/'v1/metrics/stats.py', PREP/'v1/core/sched/scheduler.py', PREP/'v1/engine/core.py',
        BASE/'preparation/prefill_profile_source_v502_cache/native_sources/v1/worker/gpu/model_runner.py', Path(__file__)]
    result = dict(passed=True, observations=6, distinct_descriptors=3, reset_and_empty_log_passed=True,
        native_table=output[0],
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        source_review='V2 creates graph stats from the selected target batch descriptor only when enabled. Scheduler attaches stats after model output, including an output with no request tokens. LoggingStatLogger observes each supplied scheduler stat and emits/reset tables at log intervals. This graph sink is stdout logging, not a Prometheus graph-counter implementation in the captured logger.',
        limitations='CPU-native method semantics only, not live transport/delivery completeness, actual GPU replay, kernel selection or phase timing. Tables lack per-step timestamps, so boundary tables cannot establish exact120s step counts. A future diagnostic must retain native logs, check per-engine totals against the useful-work ledger, and distinguish padding from credited work. No current flag, arithmetic, workload or quality-gate change.')
    with (PREP/'CPU_readout.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, observations=6, distinct_descriptors=3, native_table=output[0])))
