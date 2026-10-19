"""Execute exact installed scalar reservation logic with its memory guards intact."""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS

PREP = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def method(tree, owner, name):
    scope = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner) if owner else tree
    return next(n for n in scope.body if isinstance(n, ast.FunctionDef) and n.name == name)


if __name__ == '__main__':
    capture = json.loads((PREP / 'source_capture.json').read_text())
    assert all(sha(PREP / name) == row['sha256'] for name, row in capture['sources'].items())
    trees = {name: ast.parse((PREP / name).read_text()) for name in capture['sources']}
    request = method(trees['worker_utils.py'], None, 'request_memory')
    namespace = dict(math=math, format_gib=lambda n: f'{n / 2**30:.4f}')
    exec(compile('from __future__ import annotations\n' + ast.unparse(request),
        '<installed-request-memory>', 'exec'), namespace)
    reserve = namespace['request_memory']
    determine = method(trees['gpu_worker.py'], 'Worker', 'determine_available_memory')
    assignments = [n for n in ast.walk(determine) if isinstance(n, ast.Assign) and
        len(n.targets) == 1 and isinstance(n.targets[0], ast.Attribute) and
        n.targets[0].attr == 'available_kv_cache_memory_bytes']
    assert len(assignments) == 1
    deduction = compile(ast.Module(body=assignments, type_ignores=[]), '<installed-kv-deduction>', 'exec')
    cache_hash = method(trees['cache.py'], 'CacheConfig', 'compute_hash')
    ignored = next(n.value for n in cache_hash.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'ignored_factors' for t in n.targets))
    assert 'gpu_memory_utilization' in ast.literal_eval(ignored)
    cases = []
    for architecture, total_MiB in [('5090', 32607), ('4090', 24564)]:
        total = total_MiB * 2**20
        requested = []
        for utilization in [.95, .98]:
            expected = math.ceil(total * utilization)
            snapshot = NS(total_memory=total, free_memory=expected, device_='scalar-fixture')
            config = NS(gpu_memory_utilization=utilization)
            assert reserve(snapshot, config) == expected
            snapshot.free_memory -= 1
            try:
                reserve(snapshot, config)
            except ValueError:
                pass
            else:
                raise AssertionError('Native startup insufficient-free-memory guard was bypassed')
            native = NS(requested_memory=expected)
            fixture = dict(self=native, profile_result=NS(non_kv_cache_memory=8*2**30),
                cudagraph_memory_estimate_applied=2**30)
            exec(deduction, fixture)
            assert native.available_kv_cache_memory_bytes == expected - 9*2**30
            requested.append(expected)
        cases.append(dict(architecture=architecture, physical_total_MiB=total_MiB,
            requested_delta_bytes=requested[1]-requested[0],
            requested_delta_GiB=(requested[1]-requested[0])/2**30,
            fraction_unrequested_GiB=(total-requested[1])/2**30))
    assert 'torch' not in sys.modules and 'vllm' not in sys.modules
    result = dict(passed=True, source_capture_sha256=sha(PREP/'source_capture.json'),
        observer_sha256=sha(Path(__file__)), cases=cases,
        native_startup_guard_preserved=True, native_graph_memory_deduction_preserved=True,
        native_non_KV_deduction_preserved=True, native_cache_hash_excludes_memory_utilization=True,
        torch_imported=False, model_loaded=False,
        source_nodes=dict(request_memory=ast.unparse(request), KV_deduction=ast.unparse(assignments[0])),
        scope='Exact installed methods/assignment on scalar fixtures. Totals are observed physical '
        'card capacities; free-memory/profile terms are fixtures. The requested-byte delta is '
        'conditional on unchanged profiling terms, not a prediction of actual KV allocation or '
        'safe activation/workspace headroom. Native startup/graph profiling remains enabled. '
        'No numerical, performance, output-equivalence or quality qualification.')
    with (PREP/'gate.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['passed','cases','native_startup_guard_preserved',
        'native_graph_memory_deduction_preserved','torch_imported','model_loaded']}))
