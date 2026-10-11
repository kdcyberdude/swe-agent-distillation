"""CPU-only installed-endpoint rejection and exact queue-map proof."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-large-default-20261011-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Invalid installed-source closure accepted')


def main():
    began = time.monotonic()
    worker_path = HERE / (PREFIX + 'native-operation-worker-v3.py')
    worker = load(worker_path, 'v3_admission')
    builder = load(HERE / (PREFIX + 'native-operation-build-v3.py'), 'v3_source')
    assert worker_path.read_text() == builder.worker_source()
    prep = worker.read(worker.PREP)
    prior = worker.read(HERE / (PREFIX + 'native-operation-PREP-v2.json'))
    assert prep['operation'] == prior['operation'] and prep['cost'] == prior['cost']
    for name, digest in prep['source_sha256'].items():
        assert worker.sha(name) == digest
    # Real installed source endpoint, never imported or edited.
    endpoint = Path(sys.executable).parents[1] / 'lib/python3.12/site-packages/safetensors/torch.py'
    if not endpoint.is_file():
        endpoints = list((Path(sys.executable).parents[1] / 'lib').glob('python*/site-packages/safetensors/torch.py'))
        assert len(endpoints) == 1
        endpoint = endpoints[0]
    review_path = HERE / (PREFIX + 'native-operation-proof-review-v3.json')
    test_ap = HERE / (PREFIX + 'native-operation-proof-admitted-v3.json')
    worker.AP = test_ap  # Isolated imported module only; source AP remains root-owned.
    installed = {str(endpoint): worker.sha(endpoint)}
    def plan_with_sources(sources):
        review_path.write_text(json.dumps(dict(additional_source_sha256=sources)))
        plan = copy.deepcopy(prep)
        plan.update(default_off=False, dispatch_allowed=True, root_admission=dict(
            review=dict(path=str(review_path), sha256=worker.sha(review_path)), admitted=True, attempt_id='a'*32))
        test_ap.write_text(json.dumps(plan))
        return plan
    plan = plan_with_sources(installed)
    assert worker.admission(test_ap) == plan
    assert worker.queue_sources(plan) == {**plan['source_sha256'], **installed,
        str(worker.PREP): worker.sha(worker.PREP), str(test_ap): worker.sha(test_ap),
        str(review_path): worker.sha(review_path)}
    altered = plan_with_sources({str(endpoint): '0'*64})
    reject(lambda: worker.admission(test_ap))
    reject(lambda: worker.queue_sources(altered))
    plan = plan_with_sources(installed)
    review_path.write_text(json.dumps(dict(additional_source_sha256=installed, changed=True)))
    reject(lambda: worker.admission(test_ap))
    plan = plan_with_sources(installed)
    changed = copy.deepcopy(plan)
    changed['operation']['tokens'] = 1024
    test_ap.write_text(json.dumps(changed))
    reject(lambda: worker.admission(test_ap))
    old_tree = ast.parse((HERE / (PREFIX + 'native-operation-worker-v2.py')).read_text())
    new_tree = ast.parse(worker_path.read_text())
    functions = lambda tree: {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    old, new = functions(old_tree), functions(new_tree)
    assert ast.dump(old['run'], include_attributes=False) == ast.dump(new['run'], include_attributes=False)
    assert ast.dump(old['validate_plan'], include_attributes=False) == ast.dump(new['validate_plan'], include_attributes=False)
    # Retained files are test fixtures, explicitly non-authoritative and source AP differs.
    test_ap.write_text(json.dumps(dict(default_off=True, dispatch_allowed=False, test_only=True)))
    report = dict(passed=True, schema='grpo_native_source_closure_CPU_proof_v3',
        worker_sha256=worker.sha(worker_path), plan_sha256=worker.sha(worker.PREP),
        installed_endpoint=str(endpoint), installed_endpoint_sha256=installed[str(endpoint)],
        actual_installed_endpoint_bad_hash_rejected=True, queue_bad_endpoint_rejected=True,
        altered_review_bytes_rejected=True, protected_operation_mutation_rejected=True,
        exact_queue_source_map_join=True, v2_operation_costs_and_run_AST_preserved=True,
        root_AP_source_path=str(HERE / 'grpo-fullcycle-root-default-20261011-native-operation-admitted-v3.json'),
        GPU_calls=0, framework_imports=0, model_reads=0, numerical_qualified=False,
        native_CUDA_autograd_qualified=False, CPU_affinity=sorted(os.sched_getaffinity(0)),
        CPU_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_wall_seconds=time.monotonic()-began)
    assert report['CPU_affinity'] == [45] and report['CPU_peak_RSS_bytes'] < 2**30
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
