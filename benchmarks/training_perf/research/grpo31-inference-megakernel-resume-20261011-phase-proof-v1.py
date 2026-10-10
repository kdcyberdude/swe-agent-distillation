"""Focused stdlib source/selection proof. No actor, framework or profiler capture."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time
import types

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
P = 'grpo31-inference-megakernel-resume-20261011-'


def run():
    began = time.perf_counter()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and list(os.sched_getaffinity(0)) == [45]
    read_bytes = 0
    pins = {}
    def read(path):
        nonlocal read_bytes
        path = Path(path)
        before = path.stat()
        assert path.is_file() and not path.is_symlink() and before.st_size <= 2**20
        raw = path.read_bytes()
        after = path.stat()
        assert (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) == (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        read_bytes += len(raw)
        assert read_bytes <= 8 * 2**20
        pins[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw
    namespace = {'__name__': 'private_phase_candidate', '__file__': str(H / (P + 'phase-candidate-v1.py'))}
    exec(compile(read(namespace['__file__']), namespace['__file__'], 'exec'), namespace)
    real_pinned = namespace['pinned']
    def counted(path, digest):
        raw = read(path)
        assert hashlib.sha256(raw).hexdigest() == digest
        return raw
    namespace['pinned'] = counted
    gates = {}
    snapshots = namespace['compose_sources']()
    for name, tree in snapshots.items():
        compile(tree, 'private_' + name + '_source_snapshot', 'exec')
    gates['actual_grounded_serving_overlay_snapshots_compile_with_whole_inverse'] = True
    # The existing HTTP transform must run on the already ModelGuard-transformed AST.
    tools = namespace['selection_tools']()
    capture_path = ROOT / 'grpo_workstation_lab/adapters/real5_capture_runner_v2.py'
    capture = ast.parse(read(capture_path))
    function = next(n for n in capture.body if isinstance(n, ast.FunctionDef) and n.name == 'install_http_capture')
    guarded = ast.Module(body=[copy.deepcopy(function)], type_ignores=[])
    before = ast.parse("parsed.get('model') != prior.MODEL.split('/', 1)[1]", mode='eval').body
    matches = [n for n in ast.walk(guarded) if isinstance(n, ast.Compare) and ast.dump(n) == ast.dump(before)]
    assert len(matches) == 1
    class Guard(ast.NodeTransformer):
        def visit_Compare(self, node):
            if ast.dump(node) == ast.dump(before):
                return ast.parse("parsed.get('model') not in ALLOWED_MODELS", mode='eval').body
            return self.generic_visit(node)
    guarded = ast.fix_missing_locations(Guard().visit(guarded))
    transformed = tools['http_tree'](guarded)
    assert ast.unparse(transformed).count('parsed.get(\'model\') not in ALLOWED_MODELS') == 1
    assert ast.unparse(transformed).count('_trace_original_http_phase(row, body)') == 1
    gates['actual_HTTP_marker_preserves_prior_ModelGuard_and_transport_body'] = True
    authority = dict(model='gemma4-31b-native', actor_id='fresh-synthetic-actor',
                     invocation_id='fresh-synthetic-invocation', acting_base_url='http://127.0.0.1:9100/v1',
                     original_HTTP_producer_sha256=pins[str(capture_path)])
    body = json.dumps(dict(model=authority['model'], max_tokens=2048, n=1, stream=False,
                           temperature=1.0, top_p=1.0, messages=[dict(role='user', content='source fixture')])).encode()
    row = dict(request_kind='agent', request_body_sha256=hashlib.sha256(body).hexdigest(),
               proxy_upstream_endpoint=authority['acting_base_url'], ordinal=0, pid=1234)
    selected = namespace['request_selection'](row, body, [1, 2, 3], 'chatcmpl-current', authority)
    assert selected['HTTP_body_sha256'] == row['request_body_sha256'] and selected['prompt_token_count'] == 3
    assert tools['native_request_matches'](selected, 'chatcmpl-current-ab012def')
    assert namespace['request_selection']({**row, 'request_kind': 'frozen_compactor'}, body,
                                        [1, 2, 3], 'chatcmpl-current', authority) is None
    gates['actual_selection_functions_join_original_agent_body_and_rendered_IDs'] = True
    negatives = []
    def rejects(label, call):
        try:
            call()
        except (ValueError, KeyError, TypeError):
            negatives.append(label)
            return
        raise AssertionError('Accepted negative: ' + label)
    for field, value in [('request_body_sha256', '0'*64), ('proxy_upstream_endpoint', 'http://foreign/v1')]:
        rejects(field, lambda field=field, value=value: namespace['request_selection'](
            {**row, field:value}, body, [1,2,3], 'chatcmpl-current', authority))
    for field, value in [('max_tokens', 8), ('n', 2), ('stream', True), ('model', 'foreign')]:
        changed = json.dumps({**json.loads(body), field:value}).encode()
        changed_row = {**row, 'request_body_sha256':hashlib.sha256(changed).hexdigest()}
        rejects(field, lambda changed=changed, changed_row=changed_row: namespace['request_selection'](
            changed_row, changed, [1,2,3], 'chatcmpl-current', authority))
    for label, ids, external, count in [('empty_prompt', [], 'chatcmpl-current', 1),
                                      ('negative_token', [-1], 'chatcmpl-current', 1),
                                      ('too_many_inputs', [1], 'chatcmpl-current', 2),
                                      ('foreign_external_ID', [1], 'foreign', 1)]:
        rejects(label, lambda ids=ids, external=external, count=count: namespace['request_selection'](
            row, body, ids, external, authority, count))
    for native in ['chatcmpl-other-ab012def', 'chatcmpl-current-a', 'chatcmpl-current-ab012def-extra']:
        assert not tools['native_request_matches'](selected, native)
        negatives.append('foreign_or_malformed_native_ID:' + native)
    gates['phase_capacity_foreign_body_endpoint_ID_and_prompt_negatives_reject'] = True
    # Test the physical default-off entry without dependency reads or any real writer.
    script = read(H / (P + 'phase-candidate-v1.py'))
    saved = sys.argv
    try:
        sys.argv = [str(H / (P + 'phase-candidate-v1.py'))]
        entry = {'__name__':'__main__', '__file__':sys.argv[0]}
        exec(compile(script, sys.argv[0], 'exec'), entry)
    finally:
        sys.argv = saved
    gates['physical_default_off_entry_requires_no_source_actor_or_GPU_call'] = True
    # Source facts prevent redirecting this serving hypothesis to already prepared weights.
    gemma = read(ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py').decode()
    marlin = read(ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/kernels/linear/mixed_precision/marlin.py').decode()
    gm = ast.parse(gemma)
    mlp = next(n for n in gm.body if isinstance(n, ast.ClassDef) and n.name == 'Gemma4MLP')
    forward = next(n for n in mlp.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    assert [ast.unparse(n) for n in forward.body] == [
        'gate_up, _ = self.gate_up_proj(x)', 'x = self.act_fn(gate_up)',
        'x, _ = self.down_proj(x)', 'return x']
    mm = ast.parse(marlin)
    klass = next(n for n in mm.body if isinstance(n, ast.ClassDef) and n.name == 'MarlinLinearKernel')
    apply = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == 'apply_weights')
    assert 'repack' not in ast.unparse(apply)
    prepared = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == 'process_weights_after_loading')
    assert 'gptq_marlin_repack' in ast.unparse(prepared)
    gates['installed_serving_merged_gate_up_and_loadtime_Marlin_preparation_exact'] = True
    assert not any(name.startswith(('torch', 'vllm', 'nvtx')) for name in sys.modules)
    return dict(schema='grpo31_current_inference_phase_source_proof_v1', passed=all(gates.values()),
                source_review_passed=all(gates.values()), gates=gates, negative_controls=negatives,
                source_sha256=pins, blockers=[], dispatch_ready=False, runtime_hooks_installed=False,
                scope='Actual source transformations and pure selection predicates; no actual actor/capture or timing attribution.',
                resources=dict(CPU_affinity=[45], math_threads=1, CUDA_VISIBLE_DEVICES='',
                               AS_limit_bytes=1073741824, wall_limit_seconds=120,
                               source_metadata_bytes_read=read_bytes, wall_seconds=time.perf_counter()-began,
                               peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               framework_imports=0, GPU_calls=0, profiler_captures=0,
                               actual_artifact_payload_bytes=0, service_or_queue_mutations=0))


if __name__ == '__main__':
    result = run()
    target = H / (P + 'phase-proof-v1.json')
    with target.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(passed=result['passed'], gates=len(result['gates']),
                          negatives=len(result['negative_controls']), resources=result['resources'])))
