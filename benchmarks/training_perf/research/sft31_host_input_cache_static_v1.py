"""Selected-command source proof for the fixed-reset 31B host-layout screen."""
import argparse
import ast
import copy
import difflib
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HISTORICAL = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_cpu_gpu_only_prepared_candidate_v1_r1'
WORKER = ROOT / 'benchmarks/training_perf/sft.py'
ADAPTER = ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
WORKER_SHA = 'cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746'
ADAPTER_SHA = '0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8'
OPTIONS = dict(model='31b', repeats=1, trajectory=False, export_adapters=False,
    quality_inputs=None, quality_inputs_sha256=None, attention='eager', softmax='torch',
    activation_storage='cpu', checkpoint_cache='none', native_prepared_cache='gpu_only',
    native_host_input_cache='none', profile=False, profile_rank=None, profile_repetition=0,
    profile_shapes=False, capture_attention=False, capture_repetition=0, assignment='original')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def literal(node):
    try:
        return True, ast.literal_eval(node)
    except (ValueError, TypeError):
        return False, None


class SelectedCommand(ast.NodeTransformer):
    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == 'args' and node.attr in OPTIONS:
            return ast.Constant(OPTIONS[node.attr])
        return self.generic_visit(node)

    def visit_Name(self, node):
        constants = {'varying': False, 'quality_fixture': None, 'world': 6}
        if isinstance(node.ctx, ast.Load) and node.id in constants:
            return ast.Constant(constants[node.id])
        return node

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        # Short-circuit constants are enough; never execute unknown calls or source.
        known, data = literal(node.values[0])
        if known and (isinstance(node.op, ast.And) and not data or isinstance(node.op, ast.Or) and data):
            return ast.Constant(data)
        if all(literal(value)[0] for value in node.values):
            values = [literal(value)[1] for value in node.values]
            return ast.Constant(all(values) if isinstance(node.op, ast.And) else any(values))
        return node

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        known, value = literal(node.operand)
        return ast.Constant(not value) if known and isinstance(node.op, ast.Not) else node

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        values = [literal(value) for value in [node.left, *node.comparators]]
        operations = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
                      ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
                      ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
                      ast.Is: lambda a, b: a is b, ast.IsNot: lambda a, b: a is not b}
        if all(known for known, value in values) and all(type(op) in operations for op in node.ops):
            try:
                return ast.Constant(all(operations[type(op)](values[i][1], values[i+1][1]) for i, op in enumerate(node.ops)))
            except TypeError:  # Unreachable guarded expressions may compare an optional None value.
                return node
        return node

    def visit_If(self, node):
        node = self.generic_visit(node)
        known, value = literal(node.test)
        return (node.body if value else node.orelse) if known else node

    def visit_IfExp(self, node):
        node = self.generic_visit(node)
        known, value = literal(node.test)
        return (node.body if value else node.orelse) if known else node


def selected_parts(source):
    main = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    loops = [node for node in main.body if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
             and node.target.id == 'repetition']
    native = next(node for node in main.body if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "args.model == '31b'")
    assert len(loops) == 1
    parts = {}
    for name, node in [('training_update_loop', loops[0]), ('native_policy_setup_cache_none', native)]:
        selected = SelectedCommand().visit(copy.deepcopy(node))
        parts[name] = ast.dump(ast.Module(body=selected if isinstance(selected, list) else [selected],
                                         type_ignores=[]), include_attributes=False)
    return parts


def source_proof(current_worker, current_adapter):
    job = json.loads((HISTORICAL / 'job.json').read_text())
    old_worker = (HISTORICAL / 'sources' / job['source_sha256'][str(WORKER)]).read_bytes()
    old_adapter = (HISTORICAL / 'sources' / job['source_sha256'][str(ADAPTER)]).read_bytes()
    assert sha(current_worker) == WORKER_SHA and sha(current_adapter) == ADAPTER_SHA
    old, new = selected_parts(old_worker), selected_parts(current_worker)
    assert old == new, 'Selected training loop or default-none native policy setup changed'
    old_defs = {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(old_adapter).body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    new_defs = {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(current_adapter).body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    for name in ['_native_forward', 'NativeMarlinFixedBase', '_native_linear_forward',
                 'clear_native_marlin_gpu_cache', '_current_layer', '_cache_current_layer', 'select_native_marlin_base']:
        assert old_defs[name] == new_defs[name], name
    for flag, expected in [('trajectory', 'store_true'), ('export-adapters', 'store_true')]:
        call = next(n for n in ast.walk(ast.parse(current_worker)) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument'
                    and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == '--' + flag)
        assert any(k.arg == 'action' and isinstance(k.value, ast.Constant) and k.value.value == expected for k in call.keywords)
    inactive = ['evaluate_quality', 'score_local', 'aggregate_nll', 'export_training_state', 'install']
    selected = SelectedCommand().visit(copy.deepcopy(ast.parse(current_worker)))
    active_loop = next(n for n in ast.walk(selected) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'repetition')
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in inactive for n in ast.walk(active_loop))
    return {'status': 'PASS', 'historical_job': str(HISTORICAL), 'selected_command_constants': OPTIONS,
        'selected_input_facts': {'world': 6, 'varying': False, 'quality_fixture': None},
        'historical_worker_sha256': sha(old_worker), 'current_worker_sha256': sha(current_worker),
        'historical_adapter_sha256': sha(old_adapter), 'current_adapter_sha256': sha(current_adapter),
        'selected_AST_sha256': {name: sha(value.encode()) for name, value in new.items()},
        'proof_scope': 'Exactly unchanged selected update loop (reset, masked loss, forward/backward, gradient validation/clip and AdamW step) and native policy setup with new host flag none. This is syntactic source proof, not numerical scheduling or quality proof.',
        'candidate_intentional_difference': 'Same loop; layer flag inserts host-input-cache enable call before policy creation. Reviewed adapter changes only preparation/cache observations/full clear.',
        'inactive_branches': {'trajectory': False, 'export_adapters': False, 'quality_fixture': None,
                              'profile': False, 'capture_attention': False, 'varying_batch': False, 'E2B_softmax': False},
        'worker_source_diff': ''.join(difflib.unified_diff(old_worker.decode().splitlines(True), current_worker.decode().splitlines(True), fromfile='historical_gpu_only_sft.py', tofile='current_sft.py')),
        'adapter_source_diff': ''.join(difflib.unified_diff(old_adapter.decode().splitlines(True), current_adapter.decode().splitlines(True), fromfile='historical_gpu_only_adapter.py', tofile='current_adapter.py')),
        'uncertainties': ['Default-off branch source proof cannot guarantee identical runtime scheduling, board state or numerical reduction order between dates.',
            'Model header/size/stat are pinned; the full23GB checkpoint checksum is not available.',
            'Historical run is a short-screen reference, not a newly matched current-source control or training-quality result.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {24, 25})
    report = source_proof(WORKER.read_bytes(), ADAPTER.read_bytes())
    job = json.loads((HISTORICAL / 'job.json').read_text())
    unchanged = {}
    for name, digest in job['source_sha256'].items():
        if Path(name).suffix == '.py' and name not in (str(WORKER), str(ADAPTER)):
            assert sha(Path(name).read_bytes()) == digest, 'Unclassified runtime dependency changed: ' + name
            unchanged[name] = digest
    report.update(unchanged_historical_runtime_python_sha256=unchanged, checker_sha256=sha(Path(__file__).read_bytes()))
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(args.output.resolve())


if __name__ == '__main__':
    main()
