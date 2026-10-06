"""Default CPU-dry fixed-six 8/32/8 diagnostic; original arithmetic unchanged."""
import ast
from types import FunctionType
import V8_eight_stream_fixed_six_async_v1 as predecessor

globals().update({name: value for name, value in vars(predecessor).items() if not name.startswith('__')})
import V8_eight_stream_fixed_six_async_v1 as predecessor
require(digest(predecessor.__file__) == '9e08f349eef3820c01e0219ac59c045d00b2c9b2a758866d1a7e12c76275466d',
    'Exact closed eight/async coordinator source required')
IDENT = 'V8THIRTYTWOSTREAMSIXASYNCV1'
UNIT = 'grpo-lab-v8thirtytwostreamsixasyncv1.service'
PORT = 29852
ORDER = ('eight_before', 'thirtytwo', 'eight_after')
CONTRACT = {**predecessor.CONTRACT, 'order': list(ORDER),
    'untimed_profile_calls_per_case_per_mode': {'eight': 0, 'thirtytwo': 1},
    'diagnostic_torch_reserved_bytes': 12 * GIB,
    'allocator_environment_before_Torch': {key: ALLOC_CONF for key in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')},
    'allocation_policy_only': False, 'change': 'fixed32_original_calls_same_allocator_vs8'}
RESOURCE = {**predecessor.RESOURCE, 'ports': [PORT],
    'per_gpu_peak_vram_gib_estimate': 13, 'per_gpu_peak_vram_gib_estimate_by_index': [13] * 6}
PREVIOUS_CLOSED = ROOT / 'grpo_workstation_lab/experiments/V8EIGHTSTREAMSIXASYNCV1/root_actual_component_closed_v1.json'
PREVIOUS_CLOSED_SHA = 'abfaac78cd8968c7c1eade59a3953225afd46ac8e510f4bd62a4c3acaa9f8eb8'


def previous_eight_reference(rank):
    require(rank in range(6) and digest(PREVIOUS_CLOSED) == PREVIOUS_CLOSED_SHA,
        'Exact naturally closed all-six eight reference required')
    closed = json.loads(PREVIOUS_CLOSED.read_text())
    require(closed['status'] == 'pass' and len(closed['ranks']) == 6,
        'Closed eight reference must contain all six ranks')
    spec = closed['ranks'][rank]
    path = ROOT / 'grpo_workstation_lab/experiments/V8EIGHTSTREAMSIXASYNCV1' / f'rank-{rank}.json'
    require(spec['path'] == str(path) and digest(path) == spec['sha256'], 'Exact saved eight rank metadata required')
    row = json.loads(path.read_text())
    require(row['rank'] == row['physical_index'] == rank and row['GPU_uuid'] == UUIDS[rank]
        and row['strict_component_pass'] is True and row['optimizer_steps'] == 0
        and row['full_model_loaded'] is False and row['allocator_backend'] == 'cudaMallocAsync'
        and row['manifest_sha256'] == closed['manifest']['sha256'], 'Saved eight identity/raw/allocator proof required')
    return row, spec


_base_execution_gate = FunctionType(predecessor._base_execution_gate.__code__, globals(),
    argdefs=predecessor._base_execution_gate.__defaults__)


def execution_gate(output, owner_path, manifest_path, rank=None):
    require('torch' not in sys.modules and all(os.environ.get(key) == ALLOC_CONF
        for key in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')),
        'Both identical cudaMallocAsync aliases required before Torch')
    return _base_execution_gate(output, owner_path, manifest_path, rank)


def check_streams(backend, count, expected_calls, closed=False):
    require(count in (8, 32), 'Only exact eight or32 component modes allowed')
    readout, scope = backend.backward_readout(), backend.scope_readout()
    require(readout['mode'] == {8: 'eight', 32: 'thirtytwo'}[count] + '_stable_streams_original_inner_calls'
        and readout['stream_count'] == count and readout['calls'] == readout['drained_calls'] == expected_calls
        and readout['max_pending_calls'] == count and readout['original_CPU_add_order'] is True,
        'Original traversal and ordered complete drains required')
    require(len(set(scope['stream_handles'])) == count
        and scope['inner_calls'] == scope['drained_calls'], 'Stable stream identities and complete drains required')
    require(scope['closed'] == scope['state_cleared'] == closed
        and (not closed or scope['all_streams_fenced'] and all(scope['fenced_streams'])),
        'Stable stream scope lifetime differs')
    return {'backward': readout, 'scope': scope}


def worker_tree():
    tree = predecessor.worker_tree()
    counts = {'imports': 0, 'caps': 0, 'profiles': 0, 'order': 0, 'closed_counts': 0, 'references': 0}
    class CountsOnly(ast.NodeTransformer):
        def visit_Import(self, node):
            for alias in node.names:
                if alias.name == 'gemma_V8_four_stable_streams_component_v1':
                    alias.name, alias.asname = 'gemma_V8_eight_stable_streams_component_v1', 'eight'; counts['imports'] += 1
                elif alias.name == 'gemma_V8_eight_stable_streams_component_v1':
                    alias.name, alias.asname = 'gemma_V8_thirtytwo_stable_streams_component_v1', 'thirtytwo'; counts['imports'] += 1
            return node
        def visit_Name(self, node):
            node.id = {'four': 'eight', 'eight': 'thirtytwo'}.get(node.id, node.id)
            return node
        def visit_Attribute(self, node):
            self.generic_visit(node)
            node.attr = {'_FourStreamBackward': '_EightStreamBackward', '_EightStreamBackward': '_ThirtytwoStreamBackward'}.get(node.attr, node.attr)
            return node
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                node.value = {'four_before': 'eight_before', 'four_after': 'eight_after', 'four': 'eight', 'eight': 'thirtytwo',
                    'V8_eight_stream_fixed_six_async_rank_result_v1': 'V8_thirtytwo_stream_fixed_six_async_rank_result_v1'}.get(node.value, node.value)
                node.value = node.value.replace('diagnostic8GiB', 'diagnostic12GiB')
            elif node.value == 448:
                node.value = 304
            return node
        def visit_BinOp(self, node):
            if isinstance(node.op, ast.Mult) and isinstance(node.left, ast.Constant) and node.left.value == 8 \
                    and isinstance(node.right, ast.Name) and node.right.id == 'GIB':
                node.left.value = 12; counts['caps'] += 1
            return self.generic_visit(node)
        def visit_Tuple(self, node):
            if all(isinstance(n, ast.Constant) for n in node.elts) and [n.value for n in node.elts] == [4, 8, 4]:
                node.elts = [ast.Constant(value) for value in (8, 32, 8)]; counts['order'] += 1
            return self.generic_visit(node)
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == 'check_streams' and isinstance(node.args[0], ast.Name):
                if node.args[0].id in ('eight', 'thirtytwo'):
                    node.args[1] = ast.Constant(8 if node.args[0].id == 'eight' else 32); counts['closed_counts'] += 1
            return node
        def visit_Assign(self, node):
            self.generic_visit(node)
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == 'profiles':
                    require(isinstance(node.value, ast.DictComp), 'Original profile comprehension required')
                    node.value.generators[0].iter = ast.parse('((thirtytwo, 32),)', mode='eval').body
                    counts['profiles'] += 1
                elif node.targets[0].id == 'cases':
                    counts['references'] += 1
                    return [node, *ast.parse('previous_eight, previous_eight_spec = previous_eight_reference(rank)').body]
                elif node.targets[0].id == 'hashes':
                    counts['references'] += 1
                    return [node, *ast.parse("require(hashes == previous_eight['cases'][case_name]['input_sha256'], 'Saved eight input hashes differ')").body]
                elif node.targets[0].id == 'checks':
                    counts['references'] += 1
                    return [node, *ast.parse("cross_saved_eight = {phase: runs[phase]['tensor_sha256'] == previous_eight['cases'][case_name]['runs']['eight']['tensor_sha256'] for phase in ORDER}\nrequire(all(cross_saved_eight.values()), 'Saved eight full tensor hashes differ')").body]
            if isinstance(node.value, ast.Dict) and isinstance(node.targets[0], ast.Subscript) \
                    and isinstance(node.targets[0].value, ast.Name) and node.targets[0].value.id == 'cases':
                node.value.keys.extend([ast.Constant('cross_saved_eight_exact'), ast.Constant('previous_eight_reference')])
                node.value.values.extend([ast.Name(id='cross_saved_eight', ctx=ast.Load()), ast.Name(id='previous_eight_spec', ctx=ast.Load())])
                counts['references'] += 1
            return node
    tree = CountsOnly().visit(tree)
    require(counts == {'imports': 2, 'caps': 2, 'profiles': 1, 'order': 1, 'closed_counts': 2, 'references': 4},
        'Only exact count/label/cap/profile and saved-eight reference seams allowed')
    return ast.fix_missing_locations(tree)


for _name in ('memory_snapshot', 'child_command', 'wait_for_owner', 'verify_physical_rank'):
    globals()[_name] = FunctionType(getattr(predecessor, _name).__code__, globals(),
        argdefs=getattr(predecessor, _name).__defaults__)
pending_storage_observer = contextmanager(FunctionType(predecessor.pending_storage_observer.__wrapped__.__code__,
    globals(), argdefs=predecessor.pending_storage_observer.__wrapped__.__defaults__))
require(predecessor.profile_replay.__code__.co_consts.count(8) == 1, 'Exact original one profile-cap constant required')
profile_replay = FunctionType(predecessor.profile_replay.__code__.replace(co_consts=tuple(
    12 if type(value) is int and value == 8 else value.replace('diagnostic8GiB', 'diagnostic12GiB').replace('checks_against_four_after', 'checks_against_eight_after')
    if isinstance(value, str) else tuple('checks_against_eight_after' if item == 'checks_against_four_after' else item for item in value)
    if isinstance(value, tuple) else value for value in predecessor.profile_replay.__code__.co_consts)), globals(),
    argdefs=predecessor.profile_replay.__defaults__)
_scope = dict(globals())
exec(compile(worker_tree(), __file__, 'exec'), _scope)
worker = FunctionType(_scope['worker'].__code__, globals(), argdefs=predecessor.worker.__defaults__)
main = FunctionType(predecessor.main.__code__.replace(co_consts=tuple({
    'V8_eight_stream_fixed_six_async_CPU_plan_v1': 'V8_thirtytwo_stream_fixed_six_async_CPU_plan_v1',
    'V8_eight_stream_fixed_six_async_component_result_v1': 'V8_thirtytwo_stream_fixed_six_async_component_result_v1',
}.get(value, value) if isinstance(value, str) else value for value in predecessor.main.__code__.co_consts)),
    globals(), argdefs=predecessor.main.__defaults__)


if __name__ == '__main__':
    main()
