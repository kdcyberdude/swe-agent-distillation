"""Pinned actual observer/tap methods on explicit stdlib fake device objects."""
import ast
import builtins
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ADAPTERS = ROOT / 'grpo_workstation_lab/adapters'
candidate = __import__('baseline32k-vllm-witness-batch-candidate-v1')
COST = HERE / 'baseline32k-vllm-witness-batch-cost-v1.json'
OUTPUT = HERE / 'baseline32k-vllm-witness-batch-CPUproof-v1.json'


def require(value, text):
    if not value:
        raise ValueError(text)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def definitions(raw, names, scope):
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<pinned_CPU_metadata_stubs>', 'exec', dont_inherit=True), scope)


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


class Scalar:
    def __init__(self, value, events, name):
        self.value, self.events, self.name = value, events, name

    def item(self):
        self.events.append(('scalar_item', self.name))
        return self.value

    def __sub__(self, other):
        return Scalar(f32(self.value - other.value), self.events, 'current_q')


class Array:
    def __init__(self, values, events, name, gpu=True):
        self.values, self.events, self.name, self.gpu = values, events, name, gpu
        self.shape = (len(values), len(values[0])) if values and isinstance(values[0], list) else (len(values),)

    def __getitem__(self, index):
        if isinstance(index, list):
            value = [self.values[i] for i in index]
        elif isinstance(index, tuple):
            a, b = index
            value = [row[b] for row in self.values[a]] if isinstance(a, slice) else self.values[a][b]
        else:
            value = self.values[index]
        if isinstance(value, list):
            return Array(value, self.events, self.name, self.gpu)
        return Scalar(value, self.events, self.name) if self.gpu else value

    def tolist(self):
        if self.gpu:
            self.events.append(('metadata_export', self.name))
        return self.values

    def cpu(self):
        self.events.append(('metadata_export', self.name))
        return Array(self.values, self.events, self.name, False)


class Logits:
    dtype, is_cuda, ndim = 'torch.bfloat16', True, 2

    def __init__(self, rows, events, label=None):
        self.rows, self.events, self.label = rows, events, label
        self.shape = (len(rows), 262144) if label is None else (262144,)
        self.ndim = 2 if label is None else 1

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        if self.label is None:
            return Logits(self.rows, self.events, index)
        bits = struct.unpack_from('<H', self.rows[self.label], index * 2)[0]
        return Scalar(struct.unpack('<f', struct.pack('<I', bits << 16))[0], self.events, 'selected_logit')

    def stride(self, dimension):
        return 1 if dimension == -1 else 262144

    def element_size(self):
        return 2

    def data_ptr(self):
        return 0x100000 + (self.label or 0) * 524288

    def numel(self):
        return 262144 if self.label is not None else len(self.rows) * 262144

    def detach(self):
        return self

    def contiguous(self):
        return self

    def view(self, dtype):
        return self

    def cpu(self):
        self.events.append(('raw_export', self.label))
        return self

    def numpy(self):
        return self

    def tobytes(self):
        return b''.join(self.rows) if self.label is None else self.rows[self.label]

    def float(self):
        self.events.append(('q_float', self.label))
        return self


class FakeTorch:
    uint8 = 'uint8'

    def __init__(self, events, failure):
        self.events, self.failure = events, failure

    def no_grad(self):
        return SimpleNamespace(__enter__=lambda: None, __exit__=lambda *a: None)

    def logsumexp(self, row, dim):
        self.events.append(('q_logsumexp', row.label, dim))
        values = [row[i].value for i in range(4)]
        maximum = max(values)
        value = maximum + math.log(math.fsum(math.exp(x - maximum) for x in values) * 65536)
        if self.failure == 'nonfinite_current_q' and row.label == 1:
            value = float('inf')
        return Scalar(f32(value), self.events, 'lse')

    def isfinite(self, value):
        self.events.append(('q_finite',))
        return math.isfinite(value.value)

    def stack(self, arrays, dim):
        assert dim == 1
        return Array([list(r) for r in zip(*(x.values for x in arrays))], self.events, 'packed_samples')


class NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return None


def case(directory, rows, batched, failure=None):
    events, writes, descriptors = [], [], {}
    directory.mkdir(mode=0o700)
    capture = directory / 'capture'; capture.mkdir(mode=0o700)
    manifest = {'current_head_capture': {'policy_checkpoint': 'synthetic_BASE', 'policy_version': 'base'}}
    (directory / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True))

    def open_file(path, flags, mode):
        fd = os.open(path, flags, mode)
        descriptors[fd] = Path(path).name
        return fd

    def fsync(fd):
        os.fsync(fd)
        name = descriptors[fd]
        kind = 'current-head-raw' if name.startswith('current-head-raw') else 'current-head-worker' if name.startswith('current-head-worker') else 'worker'
        writes.append(kind)

    fake_os = SimpleNamespace(environ={'GRPO_LAB_CAPTURE_DIR': str(capture), 'INVOCATION_ID': 'CPU_synthetic'},
        getpid=os.getpid, open=open_file, fdopen=os.fdopen, fsync=fsync,
        O_WRONLY=os.O_WRONLY, O_CREAT=os.O_CREAT, O_EXCL=os.O_EXCL)
    writer_scope = dict(Path=Path, hashlib=hashlib, json=json, os=fake_os)
    definitions((ADAPTERS / 'vllm30_capture_tap_v1.py').read_text(), ['_write'], writer_scope)
    ordinary = SimpleNamespace(_write=writer_scope['_write'], classify_request=lambda req: False,
                              require_known_warmup_id=lambda native, warm: False)
    states = SimpleNamespace(temperature=SimpleNamespace(np=[1.0] * rows), top_p=SimpleNamespace(np=[1.0] * rows),
        top_k=SimpleNamespace(np=[262144] * rows), min_p=SimpleNamespace(np=[0.0] * rows),
        num_logprobs=[0] * rows, vocab_size=262144, seeds=SimpleNamespace(np=[2026092900 + i for i in range(rows)]),
        seeds_set=[True] * rows)
    req_states = SimpleNamespace(total_len=SimpleNamespace(gpu=Array([128] * rows, events, 'length')),
        prompt_len=SimpleNamespace(gpu=Array([128] * rows, events, 'prompt'), np=[128] * rows),
        all_token_ids=SimpleNamespace(gpu=Array([[0] * 130 for _ in range(rows)], events, 'committed_token')),
        req_id_to_index={f'CPU-{i}': i for i in range(rows)})
    sampler = SimpleNamespace(req_states=req_states, trace_replay_state=None, logprobs_mode='raw_logprobs',
        needs_logits_processing=[False] * rows, penalties_state=SimpleNamespace(use_penalty=[False] * rows), sampling_states=states)
    runner = SimpleNamespace(sampler=sampler, req_states=req_states, is_last_pp_rank=True, speculator=None,
        num_speculative_steps=0, adaptive_verification=None, batch_sharder=None, _native_M2_cache_exported=True,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_dbo=False, use_ubatching=False),
                                   scheduler_config=SimpleNamespace(async_scheduling=False)))
    tap_raw = (ADAPTERS / 'vllm30_v2_capture_tap_v2.py').read_bytes()
    runtime_scope = dict(require=require, digest=lambda x: hashlib.sha256(x).hexdigest(),
                         TAP_SHA='f4430d6c71cbd03272a130c8fee74258c504c6771a489747587f1d050ff43988')
    definitions((HERE / 'grpo31-original-K6-native-M2-actor-prep-resume-20261011-runtime-v1.py').read_text(),
                ['sampler_source', 'native_cache_witness'], runtime_scope)
    _, actual_tap = runtime_scope['sampler_source'](tap_raw)
    tap_scope = dict(os=fake_os, hashlib=hashlib, json=json, math=math, _write=ordinary._write,
        classify_request=ordinary.classify_request, require_known_warmup_id=ordinary.require_known_warmup_id,
        _native_M2_cache_witness=runtime_scope['native_cache_witness'])
    definitions(actual_tap, ['register', 'capture_postprocess'], tap_scope)
    torch_stub = FakeTorch(events, failure)
    torch_stub.no_grad = NoGrad
    original_import = builtins.__import__

    def stub_import(name, *args):
        return torch_stub if name == 'torch' else original_import(name, *args)

    scope = dict(hashlib=hashlib, os=fake_os, Path=Path, time=SimpleNamespace(time_ns=lambda: 123456),
        source=SimpleNamespace(require=require, sha=sha), ordinary=ordinary,
        _manifest=manifest, _artifact=directory, BASIS='shared_native_backbone_independent_current_head', BASE_SHA='b' * 64,
        _original_register=tap_scope['register'], _original_postprocess=tap_scope['capture_postprocess'],
        __builtins__=dict(vars(builtins), __import__=stub_import))
    definitions(candidate.SOURCE.read_text(), ['register', 'raw_bytes', 'independent_logprob',
                'observe_native_call', 'capture_postprocess'], scope)
    batch = SimpleNamespace(req_ids=[f'CPU-{i}' for i in range(rows)], num_draft_tokens=0,
        has_structured_output_reqs=False, idx_mapping_np=list(range(rows)),
        positions=Array([127] * rows, events, 'prediction'), logits_indices=list(range(rows)), has_prefill=False)
    payloads = [struct.pack('<4H', *(0x0000, 0x3F80, 0x4000, 0x4040)) * 65536 for _ in range(rows)]
    logits = Logits(payloads, events)
    tokens = [3 if i == 0 else 2 for i in range(rows)]
    counts, rejected = [1] * rows, [0] * rows
    output = SimpleNamespace(num_sampled=Array(counts, events, 'num_sampled'),
        num_rejected=Array(rejected, events, 'num_rejected'),
        sampled_token_ids=Array([[t] for t in tokens], events, 'selected_token'))
    original_calls = 0

    def original(s, x, b):
        nonlocal original_calls
        original_calls += 1
        assert s is sampler and x is logits and b is batch
        if failure in ('byte_mutation', 'signed_zero_mutation'):
            index = 1 if failure == 'byte_mutation' else 0
            data = bytearray(payloads[index])
            data[2 if failure == 'byte_mutation' else 1] ^= 1 if failure == 'byte_mutation' else 0x80
            payloads[index] = bytes(data)
        return output

    error, identity = None, False
    try:
        for i in range(rows):
            params = SimpleNamespace(n=1, logprobs=0, seed=2026092900 + i,
                temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0,
                frequency_penalty=0.0, repetition_penalty=1.0)
            if failure == 'registration_seed':
                params.seed = 1
            scope['register'](runner, SimpleNamespace(req_id=batch.req_ids[i], prompt_token_ids=list(range(128)), sampling_params=params))
        if failure == 'seed_slot': states.seeds.np[-1] += 1
        if failure == 'support': states.top_k.np[-1] -= 1
        if failure == 'position': batch.positions.values[-1] += 1
        if failure == 'missing_request': sampler._grpo_current_head_requests.pop(batch.req_ids[-1])
        if failure == 'null_counts': output.num_sampled = None
        if failure == 'null_rejected': output.num_rejected = None
        if failure == 'sample_count': counts[-1] = 2
        if failure == 'rejection_count': rejected[-1] = 1
        if failure == 'negative_token': output.sampled_token_ids.values[-1][0] = -1
        observer = candidate.make(scope['observe_native_call'], torch_stub, enabled=True) if batched else scope['observe_native_call']
        actual = observer(original, sampler, logits, batch)
        identity = actual is output
        # Simulate the unchanged native post-update, then execute original tap/commit methods.
        for i in range(rows):
            req_states.total_len.gpu.values[i] += counts[i]
            req_states.all_token_ids.gpu.values[i][128] = tokens[i]
        if failure == 'committed_token': req_states.all_token_ids.gpu.values[-1][128] += 1
        scores = SimpleNamespace(logprob_token_ids=[[t] for t in tokens], logprobs=[[-10.0] for _ in tokens])
        async_output = SimpleNamespace(copy_event=SimpleNamespace(synchronize=lambda: events.append(('copy_join',))),
            num_sampled_tokens_np=Array(counts, events, 'CPU_counts', False),
            sampled_token_ids=Array([[t] for t in tokens], events, 'CPU_tokens', False), logprobs_tensors=scores)
        scope['capture_postprocess'](runner, batch, async_output, None)
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    records = {p.name: json.loads(p.read_text()) for p in sorted(capture.glob('*.json'))}
    return dict(error=error, records=records, durable_write_order=writes,
        scorer_trace=[list(x) for x in events if x[0].startswith('q_')],
        native_sampler_calls=original_calls, original_output_identity=identity,
        raw_exports=sum(x[0] == 'raw_export' for x in events),
        metadata_exports=sum(x[0] == 'metadata_export' for x in events),
        evidence=getattr(observer, 'last_evidence', None) if 'observer' in locals() else None)


def run():
    began = time.monotonic(); cost = json.loads(COST.read_text())['CPU_screen']
    assert os.sched_getaffinity(0) == {43}
    resource.setrlimit(resource.RLIMIT_AS, (cost['host_RAM_bytes'], cost['host_RAM_bytes']))
    signal.alarm(cost['wall_seconds'])
    require(not any(n == 'torch' or n.startswith(('torch.', 'numpy', 'triton', 'cutlass')) for n in __import__('sys').modules), 'No real framework imports')
    results = []
    failures = [None, 'byte_mutation', 'signed_zero_mutation', 'nonfinite_current_q', 'registration_seed',
                'seed_slot', 'support', 'position', 'missing_request', 'null_counts', 'null_rejected',
                'sample_count', 'rejection_count', 'negative_token', 'committed_token']
    with tempfile.TemporaryDirectory(prefix='baseline32k-vllm-witness-batch-CPU-') as tmp:
        for rows, failure in [(1, None), *((2, f) for f in failures)]:
            old = case(Path(tmp) / f'control-{len(results)}', rows, False, failure)
            new = case(Path(tmp) / f'candidate-{len(results)}', rows, True, failure)
            for key in ('error', 'records', 'durable_write_order', 'scorer_trace', 'native_sampler_calls', 'original_output_identity'):
                assert old[key] == new[key], (rows, failure, key)
            assert bool(old['error']) == (failure is not None)
            if failure is None:
                assert len(new['records']) == rows * 3 and new['native_sampler_calls'] == 1 and new['original_output_identity']
                assert new['raw_exports'] == (2 if rows == 2 else old['raw_exports'])
            results.append(dict(rows=rows, failure=failure, matching_original_semantics=True,
                retained_control=old, retained_candidate=new))
    expected, adapter = candidate.controls()
    assert candidate.signature(expected['observe_native_call'].__code__) != candidate.signature(adapter.__code__)
    disabled_rejected = False
    try: candidate.make(None, None)
    except ValueError: disabled_rejected = True
    assert disabled_rejected
    signal.alarm(0)
    files = [Path(__file__), Path(candidate.__file__), COST, candidate.SOURCE,
             ADAPTERS / 'vllm30_v2_capture_tap_v2.py', ADAPTERS / 'vllm30_capture_tap_v1.py',
             ADAPTERS / 'native_current_head_adapter_capture_v1.py',
             HERE / 'grpo31-original-K6-native-M2-actor-prep-resume-20261011-runtime-v1.py']
    return dict(schema='baseline32k_vllm_witness_batch_CPUproof_v1', status='PASS', seconds=time.monotonic() - began,
        cases=results, default_off_rejected=True, original_observer_body_bytecode_unchanged=True,
        original_independent_scorer_bytecode_unchanged=True, native_M2_seed_tap_and_current_postprocess_unchanged=True,
        source_sha256={str(p): sha(p) for p in files}, framework_imports=False, GPU_work=False,
        real_payload_bytes_read=0, source_control_and_fake_backend_only=True,
        actual_Torch_FP32_reduction_or_CUDA_stream_order_qualified=False,
        candidate_performance_qualified=False, actor_binding_qualified=False, full_GRPO_cycle_qualified=False)


if __name__ == '__main__':
    assert not OUTPUT.exists()
    result = run(); OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], seconds=result['seconds'], cases=len(result['cases']),
                         output=str(OUTPUT), SHA256=sha(OUTPUT), framework_imports=False, GPU_work=False)))
