"""CPU43/source-only proof. Metadata standins are labelled; no framework import."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'baseline32k-SFT600-observer-CPUproof-v1.json'
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
BEGAN = time.monotonic()
CHECKS = []


def check(ok, name):
    if not ok:
        raise AssertionError(name)
    CHECKS.append(name)


def rejects(function, name):
    try:
        function()
    except (ValueError, AssertionError):
        CHECKS.append(name)
    else:
        raise AssertionError(name)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def only_function(path, name):
    tree = ast.parse(path.read_text())
    node, = [x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x.name == name]
    namespace = {'__file__': str(path), 'Any': object}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


class Handle:
    def __init__(self, rows, callback):
        self.rows, self.callback = rows, callback
    def remove(self):
        if self.callback in self.rows:
            self.rows.remove(self.callback)


class Metadata:
    def __init__(self, shape, *, grad=False, elements=None):
        self.shape = shape; self.requires_grad = grad; self._version = 0; self.hooks = []
        self.ndim = len(shape); self.dtype = 'BF16'; self.device = SimpleNamespace(type='cuda')
        self.is_meta = False; self.elements = elements
    def numel(self):
        if self.elements is not None:
            return self.elements
        value = 1
        for dim in self.shape:
            value *= dim
        return value
    def detach(self):
        return Metadata(self.shape)
    def requires_grad_(self, enabled):
        self.requires_grad = enabled
        return self
    def register_hook(self, callback):
        self.hooks.append(callback)
        return Handle(self.hooks, callback)
    def fire(self, incoming):
        for callback in list(self.hooks):
            check(callback(incoming) is None, 'Tensor timing callback preserves incoming gradient')


class Event:
    count = 0
    def __init__(self, *, enable_timing):
        assert enable_timing is True
        self.done = False; self.ordinal = None
    def record(self):
        Event.count += 1; self.ordinal = Event.count; self.done = True
    def query(self):
        return self.done
    def elapsed_time(self, other):
        return float(other.ordinal - self.ordinal)


class Clock:
    def __init__(self):
        self.now = 1_000_000_000
    def __call__(self):
        self.now += 1_000_000
        return self.now


class Linear:
    def __init__(self, inputs, outputs, grad):
        self.in_features, self.out_features = inputs, outputs
        self.weight = Metadata((outputs, inputs), grad=grad); self.hooks = []
    def register_forward_hook(self, callback):
        self.hooks.append(callback)
        return Handle(self.hooks, callback)
    def fire(self, inputs):
        for callback in self.hooks:
            callback(self, (inputs,), None)


def fake_framework():
    framework = SimpleNamespace(bfloat16='BF16', nn=SimpleNamespace(Linear=Linear), state=True)
    framework.is_grad_enabled = lambda: framework.state
    @contextmanager
    def enabled_grad():
        old = framework.state; framework.state = True
        try:
            yield
        finally:
            framework.state = old
    framework.enable_grad = enabled_grad
    class Function:
        @classmethod
        def apply(cls, hidden, start, group, *parameters):
            ctx = SimpleNamespace(needs_input_grad=(hidden.requires_grad, False, False,
                                  *(p.requires_grad for p in parameters)))
            ctx.save_for_backward = lambda value: setattr(ctx, 'saved_tensors', (value,))
            old = framework.state; framework.state = False
            try:
                output = cls.forward(ctx, hidden, start, group, *parameters)
            finally:
                framework.state = old
            framework.ctx = ctx
            return output
    def grad(output, targets, **kwargs):
        framework.actual_grad_call = (output, targets, kwargs)
        return tuple(None if index == 0 else Metadata(p.shape) for index, p in enumerate(targets))
    framework.autograd = SimpleNamespace(Function=Function, grad=grad)
    framework.sync_calls = 0
    def sync():
        framework.sync_calls += 1
    framework.cuda = SimpleNamespace(Event=Event, synchronize=sync)
    return framework


def observer(framework, **kwargs):
    return OBS.Observer(framework, rank=0, gpu_UUIDs=UUIDS, common_start_ns=1_000_000_000,
                        enabled=True, clock=Clock(), **kwargs)


OBS_PATH = HERE / 'baseline32k-SFT600-observer-v1.py'
READER_PATH = HERE / 'baseline32k-inference600-observer-v1.py'
SMALL_PATH = HERE / 'baseline32k-native-sft-loop-v1.py'
LARGE_PATH = HERE / 'baseline32k-large-sft-sustained-worker-v1.py'
GROUP_PATH = HERE / 'grpo-fullcycle-large-default-20261011-fullmodel-v1.py'
HEAD_PATH = ROOT / 'benchmarks/resum_training.py'
WORK_PATH = HERE / 'baseline32k-large-useful-work-v1.py'
UUIDS = tuple(f'GPU-metadata-only-{index}' for index in range(6))
OBS = load(OBS_PATH, 'source_only_SFT600_observer')
check(not any(name.split('.')[0] in ('torch', 'transformers', 'numpy', 'pynvml') for name in sys.modules),
      'Observer source import has zero framework/NVML imports')
rejects(lambda: OBS.Observer(None, rank=0, gpu_UUIDs=UUIDS, common_start_ns=1), 'Observer default-off rejects')
framework = fake_framework(); capture = observer(framework)
small = only_function(SMALL_PATH, 'main'); large = only_function(LARGE_PATH, 'run')
small_bound = OBS.bind_small_main(small, capture, enabled=True)
large_bound = OBS.bind_large_run(large, capture, enabled=True)
check(small_bound.sft600_source_inverse_verified and large_bound.sft600_source_inverse_verified,
      'Actual small main and large run complete source inverses')
rejects(lambda: OBS.bind_small_main(small, capture), 'Small adapter default-off rejects')
rejects(lambda: OBS.bind_large_run(large, capture), 'Large adapter default-off rejects')
scheduler = load(GROUP_PATH, 'source_only_original_group_scheduler')
private_scheduler = OBS.bind_large_scheduler(scheduler, capture, enabled=True)
check(private_scheduler.checkpoint_function.sft600_source_inverse_verified
      and private_scheduler.scope.sft600_source_inverse_verified
      and private_scheduler.scope.__wrapped__.__globals__['require'] is scheduler.require,
      'Actual contextmanager uses original underlying namespace and private checkpoint')
rejects(lambda: OBS.bind_large_scheduler(scheduler, capture), 'Native scheduler adapter default-off rejects')
head_original = only_function(HEAD_PATH, 'selected_logprobs')
head_private = OBS.private(head_original, capture, [
    ('results.append(checkpoint(one_chunk, preceding, targets, use_reentrant=False))',
     'results.append(_sft600.head_checkpoint(checkpoint, one_chunk, preceding, targets, head, use_reentrant=False))', 1)])
check(head_private.sft600_source_inverse_verified, 'Original SFT FP32 softcap selected_logprobs complete source inverse')
check(small.__globals__.get('_sft600') is None and large.__globals__.get('_sft600') is None
      and scheduler.scope.__wrapped__.__globals__['checkpoint_function'] is scheduler.checkpoint_function,
      'Original function and module globals remain untouched')
rejects(lambda: capture.validate_rank(1, 6, UUIDS), 'Actual rank mapping mismatch rejects')
rejects(lambda: capture.validate_rank(0, 5, UUIDS), 'Non-all6 actual world rejects')
rejects(lambda: capture.validate_rank(0, 6, tuple(reversed(UUIDS))), 'Actual UUID mapping mismatch rejects')
args = SimpleNamespace(model='e2b', attention='sdpa', softmax='torch', activation_storage='gpu',
                       checkpoint_cache='none', trajectory=True, minimum_training_seconds=600.)
capture.small_guard(args, 0, 6, UUIDS)
args.attention = 'eager'
rejects(lambda: capture.small_guard(args, 0, 6, UUIDS), 'Noncurrent small attention recipe rejects')

# Execute the actual instrumented original NativeGroup guard/control flow.
# These220 scalar metadata slots deliberately do NOT assert actual model shapes.
parameters = []
for layer in range(60):
    for projection in (('q_proj', 'v_proj') if layer < 50 else ('q_proj',)):
        for stem in ('lora_A', 'lora_B'):
            parameter = Metadata((1,), grad=True, elements=43826981 if not parameters else 1)
            parameters.append((f'text_model.layers.{layer}.self_attn.{projection}.{stem}.weight', parameter))
policy = SimpleNamespace(named_parameters=lambda: iter(parameters))
trace = []
cursor = SimpleNamespace(windows=(('forward', 56), ('backward', 56)), index=0, window=None, failed=False)
weights = SimpleNamespace(cursor=cursor, rows=[], failed=False,
    backend=SimpleNamespace(retain_after_failure=lambda error: trace.append('original_failure_retained')))
def begin(phase, start):
    trace.append((phase, start)); cursor.index += 1; cursor.window = (phase, start)
def retire():
    trace.append('retire'); cursor.window = None
@contextmanager
def recompute():
    trace.append('replay_enter')
    yield
    trace.append('replay_exit')
weights.begin, weights.retire, weights.recompute = begin, retire, recompute
weights.backward_complete = lambda: trace.append('actual_backward_complete')
capture.large_work = {start: [111, 222] for start in range(0, 60, 4)}; capture.set_update(1)
checkpoint = private_scheduler.checkpoint_function(framework, weights, policy, starts=(56,), enabled=True)
hidden = Metadata((1, 32140, 5376)); incoming = Metadata(hidden.shape)
def original_group(value, start):
    trace.append(('original_group', start, framework.state))
    output = Metadata(value.shape); output.device = value.device
    return output
checkpoint(original_group, hidden, 56, use_reentrant=False, early_stop=False)
framework.state = False
gradients = checkpoint.function.backward(framework.ctx, incoming)
framework.state = True
actual_output, actual_targets, grad_kwargs = framework.actual_grad_call
check(grad_kwargs == dict(grad_outputs=incoming, retain_graph=False, create_graph=False, allow_unused=True)
      and actual_targets == framework.ctx.parameters, 'Actual native autograd.grad incoming/ordered target arguments unchanged')
check(gradients[0] is None and gradients[3] is None and len(gradients) == 3 + len(actual_targets),
      'Actual original optional-input and unused-parameter slots preserved')
check(trace.index('replay_exit') < trace.index('actual_backward_complete')
      and checkpoint.complete(backward=True)['windows'] == 2,
      'Actual group replay precedes native backward completion and retirement')
capture.synchronize(framework.cuda.synchronize)
check([row['phase'] for row in capture.rows] == ['forward', 'replay', 'backward']
      and [row['useful_flops'] for row in capture.rows] == [111, 0, 222]
      and framework.sync_calls == 1, 'Existing natural fence called once; initial F/replay0/native VJP events')

# Exact frozen-head callback seams preserve the original returned tensor and gradient.
head = SimpleNamespace(weight=Metadata((100, 5376)))
preceding = Metadata((7, 5376), grad=True); scores = Metadata((7,), grad=True)
checkpoint_calls = []
def original_checkpoint(function, states, labels, **kwargs):
    checkpoint_calls.append((function, states, labels, kwargs)); return scores
chunk_function = lambda states, labels: scores
labels = object()
returned = capture.head_checkpoint(original_checkpoint, chunk_function, preceding, labels, head, use_reentrant=False)
check(returned is scores and checkpoint_calls == [(chunk_function, preceding, labels, {'use_reentrant': False})],
      'Original selected-head checkpoint function/inputs/return identity unchanged')
scores.fire(object()); preceding.fire(object())
capture.synchronize(framework.cuda.synchronize)
check([row['useful_flops'] for row in capture.rows[-2:]] == [2 * 7 * 100 * 5376] * 2,
      'Frozen original head initial F and input VJP credited once; checkpoint replay F excluded')

# Small initial-FW scalar counters run on actual forward hooks; replay receives no extra work.
small_capture = observer(framework); small_capture.set_update(1)
linears = [Linear(4, 5, False), Linear(5, 3, True)]
small_capture.install_small(framework, SimpleNamespace(modules=lambda: iter(linears)), lambda: 'forward')
config = SimpleNamespace(layer_types=('sliding_attention', 'full_attention'), sliding_window=16,
                         num_attention_heads=2, num_kv_shared_layers=1)
with small_capture.small_forward(101, config, (8, 8)):
    linears[0].fire(Metadata((101, 4)))
    linears[1].fire(Metadata((101, 5), grad=True))
with small_capture.small_backward():
    linears[1].fire(Metadata((101, 5), grad=True))  # Labelled replay: collector is inactive.
small_capture.synchronize(framework.cuda.synchronize)
af, ab = OBS.attention_split(101, config, (8, 8))
check([row['useful_flops'] for row in small_capture.rows] == [2 * 101 * (4 * 5 + 5 * 3) + af,
      2 * (2 * 101 * 5 * 3) + ab], 'Actual initial-linear flags and original attention estimate split; replay excluded')
attention_original = only_function(ROOT / 'benchmarks/training_perf/varying_input.py', 'useful_attention_flops')
check(af + ab == attention_original([101], config, (8, 8)), 'Small split equals original retained attention estimator')
small_capture.close()
check(all(not linear.hooks for linear in linears), 'Owned forward/tensor timing hooks cleaned without changing methods')

# Valid synthetic scalar geometry verifies conservation against the actual original
# large report. These deliberately synthetic output sizes are NOT a model fixture.
large_config = SimpleNamespace(num_hidden_layers=60, num_kv_shared_layers=0,
    layer_types=tuple('full_attention' if index % 6 == 5 else 'sliding_attention' for index in range(60)),
    sliding_window=16, num_attention_heads=2)
modules = []
for index in range(110):
    layer = index // 2 if index < 100 else index - 50
    stem = 'q_proj' if index >= 100 or index % 2 == 0 else 'v_proj'
    outputs = 7075 if index < 109 else 7065
    modules.append((f'text_model.layers.{layer}.self_attn.{stem}', SimpleNamespace(
        lora_A=SimpleNamespace(weight=Metadata((32, 5376), grad=True)),
        lora_B=SimpleNamespace(weight=Metadata((outputs, 32), grad=True)))))
owner = SimpleNamespace(shapes={})
for layer in range(60):
    for index in range(6 if layer < 10 else 7):
        stem = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')[index]
        owner.shapes[(str(layer), f'model.language_model.layers.{layer}.self_attn.{stem}')] = (23 + index, 29)
large_policy = SimpleNamespace(text_model=SimpleNamespace(config=large_config,
    embed_tokens=SimpleNamespace(weight=Metadata((1,))),
    layers=[SimpleNamespace(self_attn=SimpleNamespace(head_dim=8)) for _ in range(60)]),
    named_modules=lambda: iter(modules), lm_head=SimpleNamespace(weight=Metadata((100, 5376))))
original_report = load(WORK_PATH, 'source_only_original_useful_report').report(large_policy, owner, 101, 7)
scalar_work, scalar_head = OBS.large_split(large_policy, owner, 101, 7)
check(sum(sum(row) for row in scalar_work.values()) + 2 * scalar_head ==
      original_report['useful_model_training_flops_estimate'], 'Large F/B group split conserves actual original report on scalar geometry')
capture.configure_large(large_policy, owner, 101, 7, original_report)
bad_report = dict(original_report, useful_model_training_flops_estimate=0)
rejects(lambda: capture.configure_large(large_policy, owner, 101, 7, bad_report),
        'Changed retained useful-work total rejects before measurement')

# Reuse the real leaf minute reader; no local boundary reader or interpolation.
reader_module = load(READER_PATH, 'source_only_shared_minute_reader')
reader = reader_module.MinuteFlops(t0=1., t0_UTC='metadata-only', geometries={}, active_gpus=tuple(range(6)))
capture.add_to_reader(reader)
readout = reader.finish(observed_end=601., capture_complete=True)
check(len(readout['windows']) == 10 and len(readout['windows'][0]['per_GPU']) == 6,
      'Actual shared reader returns ten fixed600 windows/all6 scope')
check(all(row['start_ns_min'] <= row['start_ns_max'] and row['end_ns_min'] <= row['end_ns_max']
          and row['stream_join_verified'] and row['time_bounds_verified'] for row in capture.rows),
      'Inner bounds retained and outer bounds joined only by completed existing device fence')
limited = observer(framework, event_cap=1); limited.set_update(1)
one = limited.begin('one', 'forward', 1)
check(limited.begin('two', 'forward', 1) is None and limited.capture_disabled
      and limited.gap['useful_flops'] is None, 'Event capacity preserves native work and emits bounded unknown gap')
limited.end(one); limited.synchronize(framework.cuda.synchronize); limited.close()
limited_reader = reader_module.MinuteFlops(t0=1., t0_UTC='metadata-only', geometries={}, active_gpus=tuple(range(6)))
limited.add_to_reader(limited_reader)
limited_result = limited_reader.finish(observed_end=601., capture_complete=False)
check(len(limited.receipt()['records']) == 2 and not limited.receipt()['capture_complete']
      and limited_result['windows'][0]['per_GPU'][0]['useful_FLOPs_upper'] is None,
      'Shared reader keeps overflow affected window upper unknown without discarding captured work')
head_limited = observer(framework, event_cap=1); head_limited.set_update(1)
head_states = Metadata((7, 5376), grad=True); head_scores = Metadata((7,), grad=True)
head_returned = head_limited.head_checkpoint(lambda *args, **kwargs: head_scores,
    chunk_function, head_states, labels, head, use_reentrant=False)
head_scores.fire(object()); head_states.fire(object())
check(head_returned is head_scores and head_limited.capture_disabled,
      'Already-registered original head callbacks preserve native work when backward capture overflows')
head_limited.close()
record_limited = observer(framework, record_cap=1); record_limited.set_update(1)
with record_limited.small_forward(101, config, (8, 8)):
    pass
with record_limited.small_backward():
    pass
check(len(record_limited.receipt()['records']) == 1 and record_limited.capture_disabled,
      'Reserved record capacity keeps first small forward/backward native execution safe')
calibration_limited = observer(framework); calibration_limited.set_update(1)
calibration_limited.calibrations = [{} for _ in range(128)]
before_syncs = framework.sync_calls
calibration_limited.synchronize(framework.cuda.synchronize)
check(framework.sync_calls == before_syncs + 1 and calibration_limited.capture_disabled,
      'Calibration capacity preserves one original fence and disables capture')
unknown = observer(framework); unknown.set_update(1)
ticket = unknown.begin('unresolved_VJP', 'backward', None)
check(unknown.receipt()['capture_complete'] is False and unknown.receipt()['records'][0]['end_ns_max'] is None,
      'Unfinished/unknown VJP remains nullable and incomplete')
capture.close()
check(not preceding.hooks and not scores.hooks, 'Original tensor timing callbacks removed')
check(capture.receipt()['capture_complete'] is False and capture.receipt()['observed_end_ns'] < capture.common_end_ns,
      'Completed units before600 cannot certify complete capture')
failed_capture = observer(framework)
failed_capture.close(failed=True)
check(failed_capture.receipt()['run_failed'] and not failed_capture.receipt()['capture_complete'],
      'Worker failure cannot certify capture completion')
check(not any(name.split('.')[0] in ('torch', 'transformers', 'numpy', 'pynvml') for name in sys.modules),
      'Entire proof executed without framework/NVML imports')
elapsed = time.monotonic() - BEGAN
check(elapsed <= 120, 'CPU-only proof bounded120s')
pins = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in
        (OBS_PATH, READER_PATH, SMALL_PATH, LARGE_PATH, GROUP_PATH, HEAD_PATH, WORK_PATH,
         HERE / 'baseline32k-small-sft-pm-worker-v3.py', HERE / 'baseline32k-small-sft-mlp-chunks-v1.py', Path(__file__))}
result = dict(schema='baseline32k_SFT600_observer_CPUproof_v1', passed=True, checks=CHECKS,
    source_pins=pins, cpu=43, elapsed_seconds=elapsed, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    framework_imports=0, GPU_calls=0, tensor_math_exercised=False, data_access=False, network_calls=0,
    source_inverse_verified=True, metadata_fixture='Scalar standins execute actual source control/guard functions; model shapes and tensor derivatives remain unverified',
    measurement_ready=False, unknowns=['Runtime CUDA event/whole-device fence completion and clock placement',
        'Fine-grained small shared-KV/PLE VJP timing; only complete backward envelope is safe',
        'Actual numerical/gradient equivalence and performance overhead', 'Real common600 root ingress/all6 collection'],
    frozen_workers_changed=False, qualification=False)
OUT.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
print(json.dumps(dict(passed=True, checks=len(CHECKS), elapsed_seconds=elapsed,
                     json_bytes=OUT.stat().st_size, sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))
