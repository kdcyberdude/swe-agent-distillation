"""Default-off prototype: batch witness transfers, preserving original bodies.

Root must supply its existing Torch module and exact unwrapped CURRENT observer.
This module imports no frameworks, patches no globals, and grants no authority.
"""
import ast
import copy
import hashlib
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace

SOURCE = Path('/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/native_current_head_capture_v1.py')
SOURCE_SHA = 'c567cc498061b18ebb9f14b3e6666d0fce528f391ba4aa1b81fe0113fdfbe154'


def signature(code):
    constants = tuple(signature(x) if isinstance(x, CodeType) else (type(x).__name__, repr(x))
                      for x in code.co_consts)
    return (code.co_code, code.co_names, code.co_varnames, code.co_argcount,
            code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags,
            code.co_freevars, code.co_cellvars, constants, code.co_exceptiontable)


def controls():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen original CURRENT source required')
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)
             and n.name in ('observe_native_call', 'raw_bytes', 'independent_logprob')]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec', dont_inherit=True), namespace)
    # The installed adapter changes exactly this metadata field, not witness math.
    adapter = copy.deepcopy(next(n for n in nodes if n.name == 'observe_native_call'))
    changes = 0
    for node in ast.walk(adapter):
        if isinstance(node, ast.Dict):
            for i, key in enumerate(node.keys):
                if isinstance(key, ast.Constant) and key.value == 'policy_version' and isinstance(node.values[i], ast.Constant):
                    node.values[i] = ast.parse("_manifest['current_head_capture']['policy_version']", mode='eval').body
                    changes += 1
    assert changes == 1
    other = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[adapter], type_ignores=[])),
                 str(SOURCE), 'exec', dont_inherit=True), other)
    return namespace, other['observe_native_call']


class HostField:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        return HostField(value) if isinstance(value, list) else SimpleNamespace(item=lambda: value)


class OutputView:
    def __init__(self, original, rows):
        self.original = original
        self.num_sampled = HostField([r[0] for r in rows])
        self.num_rejected = HostField([r[1] for r in rows])
        self.sampled_token_ids = HostField([[r[2]] for r in rows])


class PhaseBytes:
    def __init__(self, logits, original_raw):
        self.logits, self.original_raw = logits, original_raw
        self.phase, self.buffers = 'before', {}
        self.seen = {'before': [], 'after': []}

    def take(self, row):
        stride_bytes = self.logits.stride(0) * self.logits.element_size()
        offset = row.data_ptr() - self.logits.data_ptr()
        if offset < 0 or offset % stride_bytes:
            raise ValueError('Original logical row view required')
        index = offset // stride_bytes
        if not 0 <= index < len(self.logits) or index in self.seen[self.phase]:
            raise ValueError('One raw export per original row and phase required')
        if self.phase not in self.buffers:
            # Before and after are genuinely separate existing full-byte exports.
            value = self.original_raw(self.logits)
            if len(value) != len(self.logits) * 262144 * 2:
                raise ValueError('Full BF16 vocabulary byte export required')
            self.buffers[self.phase] = value
        self.seen[self.phase].append(index)
        begin = index * 262144 * 2
        return self.buffers[self.phase][begin:begin + 262144 * 2]


def make(control, torch_module, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit operation-only root activation required')
    expected, adapter = controls()
    if (signature(control.__code__) not in (signature(expected['observe_native_call'].__code__), signature(adapter.__code__))
            or signature(control.__globals__['raw_bytes'].__code__) != signature(expected['raw_bytes'].__code__)
            or signature(control.__globals__['independent_logprob'].__code__) != signature(expected['independent_logprob'].__code__)):
        raise ValueError('Exact unwrapped CURRENT method, raw export and independent scorer required')

    def observe(original, sampler, logits, batch):
        rows = len(batch.req_ids)
        active = getattr(sampler, '_grpo_current_head_requests', {})
        eligible = (rows == 2 and batch.has_prefill is False and batch.num_draft_tokens == 0
                    and logits.ndim == 2 and tuple(logits.shape) == (2, 262144)
                    and str(logits.dtype) == 'torch.bfloat16' and logits.is_cuda
                    and logits.stride(-1) == 1 and logits.stride(0) >= 262144
                    and all(native in active for native in batch.req_ids))
        if not eligible:
            observe.last_evidence = {'mode': 'original_control_fallback', 'rows': rows}
            return control(original, sampler, logits, batch)
        exports = PhaseBytes(logits, control.__globals__['raw_bytes'])
        packed = False

        def unchanged_sampler(*args):
            nonlocal packed
            output = original(*args)
            exports.phase = 'after'
            # Malformed/null outputs reach the original checks without alteration.
            if (output.num_sampled is None or output.num_rejected is None
                    or tuple(output.num_sampled.shape) != (rows,)
                    or tuple(output.num_rejected.shape) != (rows,)
                    or tuple(output.sampled_token_ids.shape) != (rows, 1)):
                return output
            # Pure integer promotion: int32 counts and int64 selected IDs, one D2H.
            packet = torch_module.stack((output.num_sampled, output.num_rejected,
                                         output.sampled_token_ids[:, 0]), dim=1)
            values = packet.cpu().tolist()
            if len(values) != rows or any(len(row) != 3 or any(type(x) is not int for x in row) for row in values):
                raise ValueError('Exact packed count/rejection/actual-token rows required')
            packed = True
            return OutputView(output, values)

        # Identical entire observer bytecode; only the raw export helper is routed.
        private = FunctionType(control.__code__, dict(control.__globals__, raw_bytes=exports.take),
                               control.__name__, control.__defaults__, control.__closure__)
        private.__kwdefaults__ = control.__kwdefaults__
        result = private(unchanged_sampler, sampler, logits, batch)
        if exports.seen != {'before': [0, 1], 'after': [0, 1]}:
            raise ValueError('Both complete before/after original row phases required')
        observe.last_evidence = dict(mode='batched_full_before_and_after', rows=rows,
            raw_export_calls=2, raw_export_bytes=sum(map(len, exports.buffers.values())),
            packed_actual_sample_metadata=packed, observer_body_bytecode_unchanged=True,
            independent_scorer_unchanged=True, ordinary_postprocess_unchanged=True,
            durable_writes_or_acknowledgments_removed=False)
        return result.original if isinstance(result, OutputView) else result

    observe.last_evidence = None
    return observe


if __name__ == '__main__':
    print('DEFAULT_OFF; NO_FRAMEWORK_IMPORTS_OR_PAYLOAD_READS_OR_GPU_AUTHORITY')
