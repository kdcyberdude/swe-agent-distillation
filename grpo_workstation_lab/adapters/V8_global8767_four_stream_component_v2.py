"""ROOT-owned original global8767 B/C/B test of four stable stream calls."""
import V8_global8767_profile_component_v2 as source_namespace

globals().update({name: value for name, value in vars(source_namespace).items() if not name.startswith('__')})
IDENT = 'V8GLOBAL8767FOURSTREAM5090V2'
UNIT = 'grpo-lab-v8global8767fourstream5090v2.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/V8_global8767_four_stream_component_v2.json'
CASE = original.CASE
SHAPES = {'forward': (1, 8767, 32, 512), 'dQ': (1, 32, 8767, 512),
          'dK': (1, 4, 8767, 512), 'dV': (1, 4, 8767, 512)}
CONTRACT = {**original.CONTRACT, 'candidate': 'gemma_V8_four_stable_streams_component_v1',
    'max_pending_original_calls': 4, 'stable_stream_count': 4,
    'CPU_add_order': 'Exact original reverse query/KV/four-query-head traversal',
    'component_only': True, 'actual_overlap_claim': False, 'production_admission': False}
source_namespace.bind_namespace(source_namespace, globals(), 29831, 29835)
preflight = FunctionType(preflight.__code__.replace(co_consts=tuple('--component' if value == '--profile' else value
    for value in preflight.__code__.co_consts)), globals())
execution_gate = retained(execution_gate, {'preflight': preflight})


def component_tree():
    tree = ast.parse(inspect.getsource(original.run_component))
    changes = {'candidate': 0, 'initial': 0, 'shapes': 0, 'readout': 0, 'scope': 0, 'capability': 0, 'traffic': 0}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and node.names[0].name == 'gemma_kv_accumulator_attention_v1':
            node.names[0].name = 'gemma_V8_four_stable_streams_component_v1'; changes['candidate'] += 1
        elif isinstance(node, ast.Call) and ast.unparse(node).startswith('shared.require(candidate._KVAccumulatedBackward.forward'):
            replacement = ast.parse("shared.require(candidate._FourStreamBackward.forward is baseline._ReleasedInputsBackward.forward "
                "and baseline.QUERY_CHUNK == candidate.QUERY_CHUNK == 1024 "
                "and baseline.BACKWARD_QUERY_HEAD_CHUNK == candidate.BACKWARD_QUERY_HEAD_CHUNK == 4, "
                "'Original forward and head4/query1024 kernels required')").body[0].value
            node.args = replacement.args; changes['initial'] += 1
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'shapes' for target in node.targets):
            node.value = ast.Name('SHAPES', ast.Load()); changes['shapes'] += 1
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'passed' for target in node.targets) and isinstance(node.value, ast.BoolOp):
            node.value = ast.parse("passed and readout['mode'] == 'four_stable_streams_original_inner_calls' "
                "and readout['calls'] == readout['drained_calls'] == 72 and readout['max_pending_calls'] == 4 "
                "and readout['stream_count'] == 4 and len(set(readout['stream_handles'])) == 4 "
                "and readout['original_CPU_add_order'] is True and readout['original_head_chunk'] == 4 "
                "and readout['original_query_chunk'] == 1024", mode='eval').body; changes['readout'] += 1
        elif isinstance(node, ast.Dict):
            if any(isinstance(key, ast.Constant) and key.value == 'worker_pid' for key in node.keys):
                node.keys.append(ast.Constant('actual_compute_capability'))
                node.values.append(ast.parse('list(torch.cuda.get_device_capability(0))', mode='eval').body)
                changes['capability'] += 1
            for key in node.keys:
                if isinstance(key, ast.Constant) and key.value == 'KV_transfer_model':
                    key.value = 'original_loop_KV_transfer_model'; changes['traffic'] += 1
    body = tree.body[0].body
    index = next(i for i, node in enumerate(body) if isinstance(node, ast.Try))
    body[index:index + 1] = [ast.With(items=[ast.withitem(ast.parse('candidate.stream_scope(device)', mode='eval').body)], body=[body[index]])]
    closing = ast.parse("scope = candidate.scope_readout()\n"
        "shared.require(scope['closed'] is True and scope['state_cleared'] is True "
        "and scope['all_streams_fenced'] is True and scope['inner_calls'] == scope['drained_calls'] "
        "and scope['max_pending_calls'] == 4, 'All four stable streams must fence and clear before terminal success')\n"
        "shared.new_json(OUT / 'four_stream_scope_closed_v1.json', {**row, 'scope': scope})").body
    body[index + 1:index + 1] = closing
    changes['scope'] += 1
    shared.require(changes == {'candidate': 1, 'initial': 1, 'shapes': 1, 'readout': 1, 'scope': 1, 'capability': 1, 'traffic': 1},
        'Exact original B/C/B component boundaries changed')
    return ast.fix_missing_locations(tree)


_scope = dict(globals())
exec(compile(component_tree(), __file__, 'exec'), _scope)
run_component = FunctionType(_scope['run_component'].__code__, globals())
run = retained(control.run, {'_run': run_component})


def main():
    parser = previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--component', action='store_true'); parser.add_argument('--manifest')
    args = parser.parse_args()
    if not args.component:
        print(json.dumps({'CPU_dry_only': True, 'id': IDENT, 'runtime_enabled': False})); return
    shared.require(args.manifest is not None, 'Original owned manifest required')
    run(args.manifest)


if __name__ == '__main__': main()
