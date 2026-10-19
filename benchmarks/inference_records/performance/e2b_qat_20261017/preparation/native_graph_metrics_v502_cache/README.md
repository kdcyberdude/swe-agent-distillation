# Native graph-statistics profiling feasibility

The pinned V2 runner can create a graph statistic from its selected target batch
descriptor on each non-dummy execution when `cudagraph_metrics` is enabled.
The scheduler attaches the statistic after model output, including an output
with no request tokens. `LoggingStatLogger` feeds those observations to native
tables of unpadded tokens, padded tokens, padding, runtime mode and frequency.
This implementation writes logs rather than graph counters in the captured
Prometheus logger. The option is disabled in the current configurations.

The CPU probe executes exact native dataclass, statistic construction and
aggregation/reset methods without importing Torch or vLLM. Six observations over
FULL, PIECEWISE and NONE descriptors produce the expected three frequency rows;
the logger then resets and emits nothing for an empty interval. The probe is
bounded to CPU26, 256 MiB address space and a 15-second alarm.

These native tables could diagnose dispatch and padding without inserting a
custom operator into a model graph. They do not carry per-step timestamps or
instrument actual replay calls. Aggregated logging can merge engines, so the
default tables also cannot establish per-GPU counts. A future diagnostic must
retain complete native logs, verify transport/count conservation and establish
engine identity before interpreting frequencies. Boundary tables cannot prove
coverage of an exact 120-second interval. Padded tokens earn no useful FLOPs.

No serving flag, prepared trial, numerical operation or quality gate is changed
by this audit. See [CPU result](CPU_readout.json), [probe source](../audit_native_graph_metrics_v502_cache.py),
[source capture](source_capture.json), and [transport source capture](transport_source_capture.json).
Static source captures use GPU-free read-only containers, one CPU and 128 MiB.
