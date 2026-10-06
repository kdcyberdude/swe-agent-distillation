"""ROOT closed-evidence verifier; default dry performs no raw/state verification."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

CORE = Path(__file__).with_name('root_verify_actual_completed_BASE_shared_cycle_v1.py')
CORE_SHA = 'b03af8fec7ed51825d28ae0213794284eb71fc8df483e63dbad22772e1ad852f'
LAB = Path(__file__).resolve().parents[1]
OUTPUT = LAB / 'reports/ROOT_actual_BASE_shared_host_MLP_cycle_qualification_v1.json'
OBSERVATION = LAB / 'reports/ROOT_actual_BASE_shared_MLP_readonly_NVML_PCIe_observation_v1.json'
OBSERVATION_SHA = '6974e2b5edca3f20ae343c266815c91d2e790af028613a17f7c0fd8b0aabd9d9'
CAP = 693633024
IMPORTS = {'launch_BASE_shared_host_cycle_parent_v2': 'launch_BASE_shared_host_MLP_cycle_parent_v1',
    'BASE_shared_host_cycle_common_v2': 'BASE_shared_host_MLP_cycle_common_v1'}
REPLACEMENTS = {
    'experiments/RESUMBASESHARED1': 'experiments/RESUMBASESHAREDMLP1',
    'RESUMBASESHARED1': 'RESUMBASESHAREDMLP1',
    'root_actual_natural_terminal_before_p3_serving_v1.json': 'root_actual_natural_terminal_before_original_update5_v1.json',
    'ROOT_actual_BASE_shared_host_cycle_natural_terminal_v1': 'ROOT_actual_BASE_shared_host_MLP_cycle_natural_terminal_v1',
    'ROOT_actual_BASE_shared_host_exact_lease_closed_v1': 'ROOT_actual_BASE_shared_host_MLP_exact_lease_closed_v1',
    'ROOT_actual_BASE_shared_host_cycle_qualification_v1': 'ROOT_actual_BASE_shared_host_MLP_cycle_qualification_v1',
}
FIXED = {
    'manifest.json': '60f2472784dd84460fdb353edaaeb6ce45de382a9a5e6d2236147e0b27947534',
    'parent_owned_v1.json': '2e5ee3d8aee45e4a6305e98de03261310debbe8971a988a4d2c40d8445872cf1',
    'parent_admission_v1.json': '410807d3dc26b446521c9678a3cf5c163aaff72a4e9f1e11a526a2055ff9ebe4',
    'historical_baseline_access_v1.json': '5d5cf95728a309c3d757f1a8d2dbd16b6623e1b1de84d531e85d0f2d96fcf1f2',
    'candidate_cycle_result.json': '69cd4b988391a5e6c6109c9963451b57310f002b58eec7d0cc15f66054cab587',
    'candidate_cycle_completion_untimed.json': 'b39dbdcdb516d0dc90b859ea646ea45469f1dd1f3dd87eba7f99135f1ddced5d',
    'root_actual_natural_terminal_before_original_update5_v1.json': 'fe21cc99de12d16fec746c8b194cdee52331cb1c02f41669f77809433e4ef6cc',
    'root_actual_exact_lease_closed_v1.json': 'e67dc134ab125f4fa2667c616c2a77bc3657f38d197697a05f3377e1b38543d4',
}


def require_MLP_cache(rows, require):
    require(set(rows) == set(map(str, range(6))), 'Actual six MLP cache rows required')
    for row in rows.values():
        backward = row['backward']; profile = backward['MLP_dense_cache_profile']
        require(backward['MLP_dense_cache_empty_before_step'] is True
            and backward['MLP_norm_alias_restored_before_step'] is True,
            'Actual MLP cache must be empty and original norm alias restored before Step')
        require(type(profile['cap_bytes']) is int and profile['cap_bytes'] == CAP
            and type(profile['retained_bytes']) is type(profile['entries']) is int
            and profile['retained_bytes'] == profile['entries'] == 0
            and profile['active_layer'] is profile['active_device'] is None
            and type(profile['peak_retained_bytes']) is int
            and 0 <= profile['peak_retained_bytes'] <= CAP,
            'Actual MLP retained-byte/cap/release proof differs')
        require(all(type(profile[name]) is int and profile[name] >= 0 for name in (
            'copy_calls', 'copied_operand_bytes', 'hits', 'layer_changes', 'clear_calls')),
            'Actual nonnegative MLP cache counters required')


def prepared_tree():
    raw = CORE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CORE_SHA, 'Original closed verifier changed'
    tree = ast.parse(raw)
    tree.body = [node for node in tree.body if not (isinstance(node, ast.If)
        and ast.unparse(node.test) == "__name__ == '__main__'")]
    import_changes, fixed_changes, observation_changes, constants = 0, 0, 0, {key: 0 for key in REPLACEMENTS}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in IMPORTS:
                    alias.name = IMPORTS[alias.name]; import_changes += 1
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'FIXED':
            node.value = ast.parse(repr(FIXED), mode='eval').body; fixed_changes += 1
        if isinstance(node, ast.Constant) and type(node.value) is str and node.value in REPLACEMENTS:
            constants[node.value] += 1; node.value = REPLACEMENTS[node.value]
        if isinstance(node, ast.BinOp) and ast.unparse(node) == "A / 'root_actual_live_resource_samples_v1.jsonl'":
            # Sparse saved device observation only; original timing/memory gates stay intact.
            node.left = ast.Name(id='G', ctx=ast.Load())
            node.right = ast.Constant('reports/' + OBSERVATION.name); observation_changes += 1
    assert import_changes == 2 and fixed_changes == observation_changes == 1 and all(constants.values())
    verify = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'verify')
    insertion = [index for index, node in enumerate(verify.body) if isinstance(node, ast.Assign)
        and ast.unparse(node) == "exact = common.compare_completed(baseline, {'rows': rows})"]
    assert len(insertion) == 1, 'Exact original compare boundary required'
    verify.body[insertion[0]:insertion[0]] = ast.parse("require_MLP_cache(rows['update'], require)\nremember(CORE, pins)").body
    result = verify.body[-1]
    assert isinstance(result, ast.Return) and isinstance(result.value, ast.Dict)
    result.value.keys.append(ast.Constant('actual_MLP_dense_cache_profiles'))
    result.value.values.append(ast.parse("{rank: row['backward']['MLP_dense_cache_profile'] for rank, row in rows['update'].items()}", mode='eval').body)
    return ast.fix_missing_locations(tree)


def execute(output):
    output = output.resolve()
    assert output.is_relative_to(LAB / 'reports') and output.suffix == '.json'
    assert hashlib.sha256(OBSERVATION.read_bytes()).hexdigest() == OBSERVATION_SHA, 'Exact sparse saved observation required'
    namespace = {'__file__': __file__, '__name__': 'ROOT_closed_MLP_verifier',
        'CORE': CORE, 'require_MLP_cache': require_MLP_cache}
    exec(compile(prepared_tree(), __file__, 'exec'), namespace)
    result = namespace['verify']()
    with output.open('x') as handle:
        json.dump(result, handle, indent=2, sort_keys=True); handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    directory = os.open(output.parent, os.O_RDONLY)
    try: os.fsync(directory)
    finally: os.close(directory)
    return {key: result[key] for key in ('actual_BASE_full144_correctness_qualified',
        'captured_input_cycle_half_elapsed_verified', 'observed_candidate_seconds', 'CUDA_initialized')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.execute:
        result = execute(args.output)
    else:
        compile(prepared_tree(), __file__, 'exec')
        result = {'status': 'CPU_closed_verifier_source_only_no_raw_or_state_reads',
            'runtime_actions': 0, 'GPU_actions': 0, 'HTTP_requests': 0,
            'actual_receipt_pin_count': len(FIXED), 'qualification_claimed': False,
            'output': str(args.output), 'ROOT_execute_required': True}
    print(json.dumps(result)); return result


if __name__ == '__main__':
    main()
