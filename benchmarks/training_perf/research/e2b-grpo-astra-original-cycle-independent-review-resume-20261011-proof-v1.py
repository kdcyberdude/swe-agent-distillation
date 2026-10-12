"""Independent stdlib regressions of exact existing refcheck helper behavior."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'e2b-grpo-astra-original-cycle-independent-review-resume-20261011-'


def main():
    ready_path = HERE / 'e2b-grpo-astra-original-cycle-resume-20261011-readiness-v2.json'
    ready = json.loads(ready_path.read_text())
    hashes = {}
    total = 0
    for name, expected in ready['refcheck_source_sha256'].items():
        path = Path(name)
        assert path.suffix in ('.py', '.json') and path.stat().st_size <= 4 * 2**20
        raw = path.read_bytes(); total += len(raw)
        assert total <= 32 * 2**20
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == expected, name
        hashes[name] = digest
    refcheck_path = HERE / 'e2b-grpo-astra-original-cycle-resume-20261011-refcheck-v1.py'
    spec = importlib.util.spec_from_file_location('independent_refcheck', refcheck_path)
    refcheck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refcheck)
    parent = HERE / 'e2b_full_cycle_parent_v3.py'
    helpers = refcheck.docker_helpers(parent.read_text())
    nodes = [n for n in ast.parse((ROOT/'benchmarks/run_one.py').read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name == 'verify']
    assert len(nodes) == 1
    with tempfile.TemporaryDirectory(dir=HERE, prefix=PREFIX+'owned-test-') as tmp:
        directory = Path(tmp)
        outputs = {}
        setup_failures = []
        for label, pytest_code in [('reference', 0), ('baseline', 1)]:
            arm = directory / label; arm.mkdir()
            def start_workspace(task, path):
                workspace = path/'workspace'; workspace.mkdir(parents=True)
                return workspace
            def command(args, **kwargs):
                if args[:2] == ['docker', 'run']:
                    return SimpleNamespace(returncode=0, stdout='a'*64, stderr='')
                if '/sandbox/setup.py' in args:
                    setup_failures.append(label)
                    return SimpleNamespace(returncode=9, stdout='', stderr='synthetic setup failure')
                if 'pytest' in args:
                    return SimpleNamespace(returncode=pytest_code, stdout='', stderr='')
                return SimpleNamespace(returncode=0, stdout='', stderr='')
            ns = dict(Path=Path, os=os, shutil=shutil, command=command, start_workspace=start_workspace,
                      test_targets=lambda patch: ['tests/test_dependency_yield_scope.py'], ENVIRONMENT_EXCLUSIONS={},
                      docker_args=lambda *a, **k: [], IMAGE='pinned-test-image', bootstrap=lambda *a, **k: None)
            exec(compile(ast.Module(body=nodes, type_ignores=[]), 'actual-run_one.verify', 'exec'), ns)
            task = dict(instance_id='fastapi_14301', test_patch='synthetic leaf', repo='fastapi/fastapi', created_at='2025-01-01')
            outputs[label] = ns['verify'](task, 'reference patch' if label == 'reference' else '', arm)
        assert setup_failures == ['reference', 'baseline'] and refcheck.outcomes(outputs['reference'], outputs['baseline'])
        intents = directory/'intents'; intents.mkdir()
        intent = dict(token='owned', collector_pid=123, name='verify-test', workspace=str(directory/'workspace'),
                      cidfile=str(intents/'docker0.cid'))
        (intents/'docker0.intent.json').write_text(json.dumps(intent))
        calls = []
        foreign = {'Id': 'b'*64, 'Name': '/verify-test',
                   'Config': {'Labels': {'codex.e2b_cycle_owner': 'foreign', 'codex.e2b_collector_pid':'123'}},
                   'Mounts': [{'Source': intent['workspace'], 'Destination':'/workspace'}]}
        def inspect_foreign(argv, **kwargs):
            calls.append(argv)
            return SimpleNamespace(returncode=0, stdout=json.dumps([foreign]), stderr='')
        try:
            helpers.cleanup_containers(intents, 'owned', inspect_foreign)
        except ValueError:
            pass
        else:
            raise AssertionError('foreign ownership was accepted')
        assert len(calls) == 1 and calls[0][1:3] == ['container', 'inspect']
        absent = helpers.cleanup_containers(intents, 'owned', lambda *a, **k:
            SimpleNamespace(returncode=1, stdout='', stderr='No such container'))
        assert absent == [{'intent': str(intents/'docker0.intent.json'), 'already_absent': True}]
    result = {'schema':'e2b_original_refcheck_independent_review_v1', 'source_pins_current':True,
        'source_bytes_hashed':total, 'source_sha256':hashes,
        'failed_fast_path_setup_still_accepts_reference_baseline_pair':True,
        'foreign_container_rejected_before_rm':True,
        'already_absent_cleanup_has_no_resource_or_actual_image_witness':True,
        'disposition':'HOLD: CPU-only remap insufficient; no runtime admission',
        'Docker_GPU_framework_snapshot_payload_actions':0}
    path = HERE/(PREFIX+'result-v1.json')
    with path.open('x') as stream: json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == '__main__': main()
