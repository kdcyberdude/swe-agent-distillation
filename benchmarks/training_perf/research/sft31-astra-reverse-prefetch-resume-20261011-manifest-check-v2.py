"""Read-only real queue validator and actual inherited controller predicates."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-astra-reverse-prefetch-resume-20261011-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_serialized(manifest_path, plan, controller_source, *, ap=None, verify_sources=True):
    # This invokes only gpu_queue.validate, never Dispatcher/sample/queue APIs.
    queue = load(HERE.parent / 'gpu_queue.py', 'read_only_actual_queue_validator')
    job = json.loads(Path(manifest_path).read_text())
    queue.validate(job, verify_sources=verify_sources)
    tree = ast.parse(controller_source)
    expressions = [node for node in ast.walk(tree) if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
        and node.value.func.id == 'require' and any(isinstance(x, ast.Subscript)
            and isinstance(x.value, ast.Name) and x.value.id == 'job' for x in ast.walk(node))]
    require(len(expressions) == 2, 'Exact complete inherited job predicate inventory')
    resource_guard = [node for node in expressions if 'diagnostic_timing' in ast.unparse(node)]
    require(len(resource_guard) == 1, 'Exactly one full original resource predicate')
    fields = sorted({x.slice.value for node in expressions for x in ast.walk(node)
        if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id == 'job'
        and isinstance(x.slice, ast.Constant)})
    require(fields == sorted(['source_sha256', 'kind', 'diagnostic_timing', 'gpus',
        'cpu_threads', 'worker_threads', 'max_ram_gib', 'timeout_seconds', 'max_gpu_memory_mib']),
        'No unexamined inherited controller job fields')
    exec(compile(ast.Module(body=resource_guard, type_ignores=[]),
                 str(manifest_path) + ':complete_actual_controller_resource_guard', 'exec'),
         {'job': job, 'plan': plan, 'require': require})
    require(set(job.get('environment', {})) == {'CUBLAS_WORKSPACE_CONFIG'}
            and job['environment']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8',
            'Only reviewed supported queue environment; NUMEXPR remains in controller')
    source_equal = False
    if ap is not None:
        ap = Path(ap).resolve()
        require(job['source_sha256'] == {**plan['source_sha256'], str(ap): sha(ap)},
                'Exact complete inherited final AP/source-union predicate')
        require(job['label'] == plan['job_label'] and job['command'] == [
            str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / (PREFIX + 'controller-v2.py')),
            '--run', '--plan', str(ap), '--output', '{output}'],
            'Exact final controller/AP command before queue output expansion')
        source_equal = True
    return dict(passed=verify_sources, manifest_sha256=sha(manifest_path),
        real_gpu_queue_validate_with_all_source_hashes=verify_sources,
        complete_actual_controller_resource_predicate=True, controller_job_fields=fields,
        final_AP_source_union_checked=source_equal,
        root_AP_source_union_pending=ap is None,
        runtime_only_checks=['actual launch PID', 'actual expanded launch argv',
                             'actual job.json/launch.json SHA and source equality',
                             'live owners and inherited leases'],
        GPU_calls=0, queue_actions=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--prep', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    source = (HERE / (PREFIX + 'inherited-controller-rendered-v2.py')).read_text()
    result = validate_serialized(args.manifest, plan, source, ap=None if args.prep else args.plan)
    if args.output:
        with args.output.open('x') as handle:
            json.dump(result, handle, indent=2)
            handle.write('\n')
    print(json.dumps(result, indent=2))
