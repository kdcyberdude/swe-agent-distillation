"""Held timing overlay; original native CURRENT arithmetic and witnesses persist.

This module never starts a service or sends a request. A fresh root-admitted
startup may import install instead of the original BASE install_head function.
"""
import argparse
import ast
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time
from types import FunctionType

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREPARATION = HERE / 'grpo31-ACTING-observer-profile-preparation-v1.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Timing:
    def __init__(self, ranges=False):
        self.ranges = ranges
        self.rows = {}

    def call(self, name, function, *args, **kwargs):
        context = nullcontext()
        if self.ranges:
            from torch.profiler import record_function
            context = record_function('ACTING_observer/' + name)
        began = time.perf_counter_ns()
        failed = True
        try:
            with context:
                result = function(*args, **kwargs)
            failed = False
            return result
        finally:
            elapsed = time.perf_counter_ns() - began
            row = self.rows.setdefault(name, dict(count=0, sum_ns=0, min_ns=None,
                max_ns=0, exceptions=0))
            row['count'] += 1
            row['sum_ns'] += elapsed
            row['min_ns'] = elapsed if row['min_ns'] is None else min(row['min_ns'], elapsed)
            row['max_ns'] = max(row['max_ns'], elapsed)
            row['exceptions'] += int(failed)


class Proxy:
    def __init__(self, target, replacements):
        self.target, self.replacements = target, replacements

    def __getattr__(self, name):
        return self.replacements[name] if name in self.replacements else getattr(self.target, name)


def clone(function, namespace):
    result = FunctionType(function.__code__, namespace, function.__name__,
        function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    if result.__code__ != function.__code__:
        raise ValueError('Original function bytecode changed')
    return result


def qualified_source():
    plan = json.loads(PREPARATION.read_text())
    for relative, expected in plan['source_sha256'].items():
        if sha(ROOT / relative) != expected:
            raise ValueError('Pinned source differs: ' + relative)
    return plan


def install():
    plan = qualified_source()
    authority_path = Path(os.environ['GRPO_LAB_ACTING_OBSERVER_PROFILE_ADMISSION']).resolve()
    authority = json.loads(authority_path.read_text())
    if not (authority.get('schema') == 'grpo31_ACTING_observer_profile_runtime_admission_v1'
        and authority.get('root_authorized_once') is True
        and authority.get('held_preparation_sha256') == sha(PREPARATION)
        and authority.get('mode') in ('wall', 'ranges')
        and authority.get('request_body_sha256') == plan['operand']['request_body_sha256']
        and authority.get('fresh_service_required') is True):
        raise ValueError('Fresh root-admitted fixed ACTING profile required')
    import native_current_head_capture_v1 as head
    # Original admission, sampler hook and exact installation receipt run first.
    head.install()
    if head._manifest['current_head_capture']['policy_version'] != 'base':
        raise ValueError('Original immutable BASE only')
    if head._manifest['source_sha256'].get(str(Path(__file__).relative_to(ROOT))) != sha(__file__):
        raise ValueError('Profile overlay absent from exact service source closure')
    if head._manifest.get('acting_observer_profile_admission') != {
        'path': str(authority_path), 'sha256': sha(authority_path)}:
        raise ValueError('Profile admission must be bound in the actual service manifest')
    timer = Timing(authority['mode'] == 'ranges')
    native = dict(head.__dict__)
    original_bytes, original_head = head.raw_bytes, head.independent_logprob
    original_write, original_sha = head.ordinary._write, head.source.sha
    native['raw_bytes'] = lambda row: timer.call('full_row_copy_sync_numpy_bytes', original_bytes, row)
    native['independent_logprob'] = lambda row, token: timer.call(
        'independent_FP32_head_math_and_scalar_sync', original_head, row, token)
    native['hashlib'] = Proxy(head.hashlib, {'sha256': lambda value: timer.call(
        'full_row_SHA256_constructor', head.hashlib.sha256, value)})
    native['source'] = Proxy(head.source, {'sha': lambda path: timer.call(
        'source_file_read_and_SHA256', original_sha, path)})
    native['ordinary'] = Proxy(head.ordinary, {'_write': lambda kind, *args: timer.call(
        'witness_encode_write_flush_fsync:' + kind, original_write, kind, *args)})
    post = head._original_postprocess
    post_namespace = dict(post.__globals__)
    post_namespace['_write'] = lambda kind, *args: timer.call(
        'witness_encode_write_flush_fsync:' + kind, original_write, kind, *args)
    native['_original_postprocess'] = clone(post, post_namespace)
    observe = clone(head.observe_native_call, native)
    def observed(original, sampler, logits, batch):
        active = getattr(sampler, '_grpo_current_head_requests', {})
        if not any(request in active for request in batch.req_ids):
            return observe(original, sampler, logits, batch)
        for request in batch.req_ids:
            witness = active[request]
            if not (witness['prompt_sha256'] == plan['operand']['prompt_token_ids_sha256']
                and witness['prompt_token_count'] == plan['operand']['prompt_tokens']):
                raise ValueError('Profile represented prompt differs')
        def ordinary_sampler(*args):
            return timer.call('original_native_sampler_total', original, *args)
        return timer.call('CURRENT_observe_native_call_total', observe,
            ordinary_sampler, sampler, logits, batch)
    head.observe_native_call = observed
    head.ordinary.capture_postprocess = clone(head.capture_postprocess, native)
    # Installed before the unchanged scheduler-finish installer, whose _after
    # then captures this wrapper. Original resident request finish runs first.
    import vllm30_v2_resident_hook_v5 as resident
    terminal = resident.after_request_finished
    def finished(runner, request):
        result = terminal(runner, request)
        active = getattr(getattr(runner, 'sampler', None), '_grpo_current_head_requests', {})
        if request not in active:
            return result
        head.source.save(head._artifact / ('ACTING-observer-timing-' + str(os.getpid())
            + '-' + str(time.time_ns()) + '.json'), dict(
                schema='grpo31_ACTING_native_CURRENT_stage_timing_v1',
                mode=authority['mode'], stages=timer.rows, native_request_id=request,
                service_manifest_sha256=sha(head._artifact / 'manifest.json'),
                held_preparation_sha256=sha(PREPARATION),
                GPU_synchronizations_added=0, native_CURRENT_function_bytecode_unchanged=True,
                copy_wall_includes_prior_GPU_readiness=True,
                nested_stage_times_not_additive=True,
                original_witness_and_terminal_result_returned=True))
        timer.rows = {}
        return result
    resident.after_request_finished = finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-proof', action='store_true')
    args = parser.parse_args()
    if not args.source_proof:
        print('DEFAULT_OFF')
        return
    plan = qualified_source()
    original = ast.parse((ROOT / 'grpo_workstation_lab/adapters/native_current_head_capture_v1.py').read_text())
    functions = {node.name: node for node in original.body if isinstance(node, ast.FunctionDef)}
    if not all(name in functions for name in ('raw_bytes', 'independent_logprob',
        'observe_native_call', 'capture_postprocess')):
        raise ValueError('Original observer functions absent')
    timer = Timing()
    for _ in range(1000):
        timer.call('wall_timer_null_calibration', lambda: None)
    print(json.dumps(dict(status='SOURCE_QUALIFIED_DEFAULT_OFF',
        sampling_or_GPU_calls=0, calibration=timer.rows, operand=plan['operand'])))


if __name__ == '__main__':
    main()
