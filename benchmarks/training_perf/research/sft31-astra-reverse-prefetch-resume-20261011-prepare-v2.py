"""Identity-only successor and complete serialized queue/controller preflight."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P = 'sft31-astra-reverse-prefetch-resume-20261011-'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sys.dont_write_bytecode = True
    began, reads = time.monotonic(), 0

    def audit(event, args):
        nonlocal reads
        if event == 'import' and args[0].split('.')[0] in ('torch', 'numpy', 'triton', 'safetensors', 'pynvml'):
            raise AssertionError('Framework/device import forbidden')
        if event == 'subprocess.Popen':
            raise AssertionError('No subprocess/GPU/queue work')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])); mode = args[1]
            if isinstance(mode, str) and not any(c in mode for c in 'wax+') and path.is_file():
                assert path.suffix not in ('.safetensors', '.bin', '.pt', '.pth')
                size = path.stat().st_size
                assert size <= 16 * 2**20 and reads + size <= 64 * 2**20
                reads += size
    sys.addaudithook(audit)
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    prior_path = HERE / (P + 'preparation-v1.json')
    assert digest(prior_path) == '181b901125c9be2c675761efc4a50ac65f3a81ccdce81f0e7de8205aa4e8e287'
    prior = json.loads(prior_path.read_text())
    worker = load(HERE / (P + 'worker-v2.py'), 'actual_reverse_V2_worker')
    controller = load(HERE / (P + 'controller-v2.py'), 'actual_reverse_V2_controller')
    assembler = load(HERE / (P + 'assemble-v2.py'), 'actual_reverse_V2_root_assembler')
    checker = load(HERE / (P + 'manifest-check-v2.py'), 'actual_reverse_V2_manifest_checker')
    prep = deepcopy(prior)
    prep['schema'] = 'sft31_reverse_prefetch_Adam1_preparation_v2'
    prep['arms']['candidate']['job_label'] = 'sft31_astra_reverse_prefetch_Adam1_resume_20261011_v2'
    arm = prep['arms']['candidate']
    earned = json.loads(Path(arm['AP']['path']).read_text())
    plan = {**earned, 'budget': worker.bounded_budget(earned['budget']),
        'numerical_capture': {'contract': prep['capture_contract']},
        'schema': 'held_reverse_V2_full_plan_PREP_not_an_AP', 'default_off': True,
        'dispatch_allowed': False, 'job_label': arm['job_label']}
    (HERE / (P + 'plan-PREP-v2.json')).write_text(json.dumps(plan, indent=2) + '\n')
    base = load(Path(arm['controller']['path']), 'unchanged_current_N1_controller')
    _, composed = controller.compose('candidate', plan, earned, base, worker)
    rendered = HERE / (P + 'inherited-controller-rendered-v2.py')
    rendered.write_text(composed['controller'])
    assert worker.ENTRY.name == P + 'worker-v2.py' and controller.ENTRY.name == P + 'controller-v2.py'
    assert worker.PREP.name == P + 'preparation-v2.json' and set(worker.APS) == {'candidate'}
    assert worker.APS['candidate'].name == P + 'admitted-candidate-v2.json'
    assert assembler.PREP == worker.PREP
    assert "diagnostic_timing=True" in assembler._source
    assert "environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'}" in assembler._source
    assert "plan['budget']=worker.bounded_budget(earned['budget'])" in assembler._source
    assert P + 'worker-v2.py' in composed['controller'] and P + 'worker-v1.py' not in composed['controller']
    assert "['productive_updates']==1" in composed['verify_cache']
    assert "record['forward_only'] is False" in composed['verifier']
    assert "protocol['reverse_first_backward_returned'] == 2" in composed['verifier']
    assert os.environ['NUMEXPR_MAX_THREADS'] == os.environ['NUMEXPR_NUM_THREADS'] == '4'
    own = [HERE / (P + suffix) for suffix in ('worker-v2.py', 'controller-v2.py',
        'assemble-v2.py', 'manifest-check-v2.py', 'prepare-v2.py', 'integration-guide-v2.md',
        'inherited-controller-rendered-v2.py', 'manifest-read-budget-failure-v2.json')]
    assembler_predecessor = HERE / 'sft31-current-first-local-attention-reference-resume-20261011-assemble-v1.py'
    additions = {str(path): digest(path) for path in own + [prior_path, assembler_predecessor, HERE.parent / 'gpu_queue.py']}
    prep['owned_source_sha256'] = {**prior['owned_source_sha256'], **additions}
    prep['source_sha256'] = {**prior['source_sha256'], **additions}
    prep['source_preparation'] = dict(original_factory_proof=prior['source_preparation'],
        identity_only_V2_controller_composition=True,
        manifest_preflight=str(HERE / (P + 'composition-check-v2.json')))
    prep['manifest_correction'] = dict(diagnostic_timing=True,
        queue_environment={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
        NUMEXPR_set_in_controller_before_provider_import=True,
        final_source_union='exact AP source_sha256 plus AP path/SHA; no arbitrary superset')
    target = HERE / (P + 'preparation-v2.json')
    target.write_text(json.dumps(prep, indent=2) + '\n')
    old_manifest_path = HERE / (P + 'queue-manifest-PREP-v1.json')
    assert digest(old_manifest_path) == '42ec87e9cd0e7d1f0d4898ac3e0dfd4b3529b0b0e6425b431c84bd53c61bd120'
    old_job = json.loads(old_manifest_path.read_text())
    manifest = {**old_job, 'label': arm['job_label'], 'diagnostic_timing': True,
        'environment': {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
        'command': [str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / (P + 'controller-v2.py')),
            '--run', '--plan', str(worker.APS['candidate']), '--output', '{output}'],
        'source_sha256': {**prep['source_sha256'], str(target): digest(target)}}
    manifest_path = HERE / (P + 'queue-manifest-PREP-v2.json')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    # Hash the complete registry separately: it is approximately50MB, while
    # provider/controller imports consume approximately15MB in this process.
    result = checker.validate_serialized(manifest_path, plan, composed['controller'], verify_sources=False)
    queue = checker.load(HERE.parent / 'gpu_queue.py', 'actual_V1_rejection_check')
    try:
        queue.validate(old_job, verify_sources=False)
    except ValueError as error:
        assert str(error) == 'Optional pinned environment only supports NCCL/CUBLAS/PYTORCH variables'
        rejected_environment = str(error)
    else:
        raise AssertionError('Frozen invalid V1 environment accepted')
    guard = next(node for node in ast.walk(ast.parse(composed['controller']))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name) and node.value.func.id == 'require'
        and 'diagnostic_timing' in ast.unparse(node))
    try:
        exec(compile(ast.Module(body=[guard], type_ignores=[]), str(rendered), 'exec'),
             {'job': old_job, 'plan': plan, 'require': checker.require})
    except KeyError as error:
        assert error.args == ('diagnostic_timing',)
    else:
        raise AssertionError('Frozen V1 missing field accepted')
    assert not any(name in sys.modules for name in ('torch', 'numpy', 'triton', 'safetensors', 'pynvml'))
    result.update(schema='sft31_reverse_prefetch_manifest_preflight_v2',
        frozen_V1_rejections=dict(environment=rejected_environment, missing_controller_field='diagnostic_timing'),
        original_tensor_and_scheduling_implementation_unchanged=True,
        explicit_V2_worker_controller_PREP_AP_identities=True,
        native_N1_reverse_reader_composed=True, NUMEXPR_before_provider_import=True,
        CPU=45, RAM_limit_bytes=1024**3, source_metadata_bytes=reads,
        seconds=time.monotonic() - began, dispatch_allowed=False)
    result['complete_source_hash_validation_pending'] = True
    (HERE / (P + 'composition-check-v2.json')).write_text(json.dumps(result, indent=2) + '\n')
    pins = {str(path): dict(bytes=path.stat().st_size, sha256=digest(path))
            for path in own + [target, manifest_path, HERE / (P + 'composition-check-v2.json')]}
    packet = dict(schema='sft31_reverse_prefetch_frozen_integration_packet_v2', frozen=True,
        default_off=True, dispatch_allowed=False, source_pins=pins, manifest_preflight=result,
        runtime_or_root_authority_proven=False,
        final_manifest_preflight_command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(HERE / (P + 'manifest-check-v2.py')), '--manifest', '{final_manifest}', '--plan', str(worker.APS['candidate'])])
    packet['frozen'] = True
    packet['complete_source_validation_pending'] = True
    packet['root_assembly_command'] = [str(ROOT / 'benchmarks/.venv/bin/python'),
        str(HERE / (P + 'assemble-v2.py')), '--run', '--arm', 'candidate', '--inputs', '{root_inputs}']
    (HERE / (P + 'integration-packet-v2.json')).write_text(json.dumps(packet, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
