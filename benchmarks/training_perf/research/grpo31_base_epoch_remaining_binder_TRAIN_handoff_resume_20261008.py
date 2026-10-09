"""Source-only original K6 math/CURRENT handoff for explicit TRAIN stable epochs."""
import argparse
import ast
import copy
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_remaining_binder_handoff_resume_20261008 as original
import grpo31_base_epoch_remaining_binder_TRAIN_stable_epoch_resume_20261008 as stable

SOURCE_SHA = 'b3061ca1560c98afbe10fdf707c060d10af9ae3567020d46423a4e91cf3af33e'
STABLE_SHA = '349897ab41d867955a0dd8e58f77cee8e13cec0402d34038c25347aef41cef05'
NATIVE_KIND = 'grpo31_TRAIN_stable_epoch_CURRENT_reuse_v1'


def stable_mapping_gate(group, functions):
    """Require the earned explicit mapping; source fixtures never admit a run."""
    original.require(original.sha(stable.PRESPEC) == stable.PRESPEC_SHA, 'Independent TRAIN prespec changed')
    prespec = original.read(stable.PRESPEC)
    original.require(group['instance_id'] == prespec['instance_id']
        and group['base_checkpoint_sha256'] == prespec['policy']['base_checkpoint_sha256']
        and group['independently_prescribed_TRAIN_group'] == {'path': str(stable.PRESPEC), 'sha256': stable.PRESPEC_SHA}
        and group['shared_unchanged_owner_explicitly_permitted'] is True and group['no_fake_owner_reset'] is True,
        'Exact independently prescribed initial BASE TRAIN group required')
    rows = group['per_attempt_epochs']
    count = stable.stable_epoch_gate([{'binding': row['binding']} for row in rows])
    epochs = []; indices = {}; mapped = []
    for index, row in enumerate(rows):
        identity = original.digest(functions['epoch_identity'](row['binding']))
        if identity not in indices:
            indices[identity] = len(epochs)
            epochs.append({'epoch_index': len(epochs), 'owner_epoch_sha256': identity,
                'binding_sha256': row['binding_sha256'], 'binding': copy.deepcopy(row['binding']), 'attempt_indices': []})
        epochs[indices[identity]]['attempt_indices'].append(index)
        mapped.append({'attempt_index': index, 'seed': original.SEEDS[index],
            'actual_epoch_index': indices[identity], 'binding_sha256': row['binding_sha256']})
    original.require(group['actual_epoch_count'] == count == len(epochs)
        and 1 <= count <= 6 and group['actual_policy_epochs'] == epochs and group['per_attempt_actual_epoch'] == mapped,
        'Exact actual contiguous epoch/attempt mapping; no fabricated owner resets')


def trees():
    if original.sha(original.__file__) != SOURCE_SHA or original.sha(stable.__file__) != STABLE_SHA:
        raise ValueError('Frozen original handoff or explicit TRAIN stable-epoch source changed')
    source = ast.parse(Path(original.__file__).read_text())
    original_functions = [copy.deepcopy(node) for node in source.body if isinstance(node, ast.FunctionDef) and node.name in ('validate_group', 'native_proof')]
    functions = copy.deepcopy(original_functions); seams = {'schema': 0, 'status': 0, 'epoch_gate': 0, 'native_kind': 0, 'native_epochs': 0}
    for function in functions:
        for node in ast.walk(function):
            if isinstance(node, ast.Constant) and node.value == 'grpo31_BASE_per_attempt_epoch_group_v1':
                node.value = stable.KIND; seams['schema'] += 1
            elif isinstance(node, ast.Constant) and node.value == 'COMPLETE_K6_BASE_EPOCH_BINDING_ONLY':
                node.value = 'COMPLETE_TRAIN_STABLE_POLICY_EPOCH_BINDING_ONLY'; seams['status'] += 1
            elif isinstance(node, ast.Constant) and node.value == 'grpo31_BASE_epoch_CURRENT_reuse_v1':
                node.value = NATIVE_KIND; seams['native_kind'] += 1
        if function.name == 'validate_group':
            for index, statement in enumerate(function.body):
                if ast.unparse(statement) == "require(len({digest(identity) for identity in identities}) == 6, 'Six distinct original ACTING/SUMMARY owner epochs required')":
                    function.body[index] = ast.parse('stable_mapping_gate(group, functions)').body[0]; seams['epoch_gate'] += 1
        else:
            call = function.body[0].value
            call.keywords.extend(ast.keyword(arg=name, value=ast.parse("group['" + name + "']", mode='eval').body)
                for name in ('actual_epoch_count', 'actual_policy_epochs', 'per_attempt_actual_epoch'))
            seams['native_epochs'] += 1
    if set(seams.values()) != {1}: raise ValueError('Exactly five explicit TRAIN metadata/provenance seams required')
    inverse = copy.deepcopy(functions)
    reverse = {stable.KIND: 'grpo31_BASE_per_attempt_epoch_group_v1',
        'COMPLETE_TRAIN_STABLE_POLICY_EPOCH_BINDING_ONLY': 'COMPLETE_K6_BASE_EPOCH_BINDING_ONLY', NATIVE_KIND: 'grpo31_BASE_epoch_CURRENT_reuse_v1'}
    for function in inverse:
        for node in ast.walk(function):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in reverse: node.value = reverse[node.value]
        if function.name == 'validate_group':
            for index, statement in enumerate(function.body):
                if ast.unparse(statement) == 'stable_mapping_gate(group, functions)':
                    function.body[index] = ast.parse("require(len({digest(identity) for identity in identities}) == 6, 'Six distinct original ACTING/SUMMARY owner epochs required')").body[0]
        else:
            function.body[0].value.keywords = [keyword for keyword in function.body[0].value.keywords if keyword.arg not in ('actual_epoch_count', 'actual_policy_epochs', 'per_attempt_actual_epoch')]
    if ast.dump(ast.Module(body=inverse, type_ignores=[]), include_attributes=False) != ast.dump(ast.Module(body=original_functions, type_ignores=[]), include_attributes=False):
        raise ValueError('Original action-density/records/CURRENT handoff changed beyond explicit TRAIN provenance')
    return ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), seams


def prepared():
    tree, _ = trees(); namespace = dict(original.__dict__, stable_mapping_gate=stable_mapping_gate)
    namespace.update(__name__='_grpo31_TRAIN_stable_epoch_original_handoff', __file__=str(Path(__file__).resolve()))
    for name, value in original.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is original.__dict__:
            function = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            function.__kwdefaults__ = value.__kwdefaults__; namespace[name] = function
    exec(compile(tree, __file__, 'exec'), namespace)
    namespace.pop('main', None)
    return namespace


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print('{"status":"DEFAULT_OFF_SOURCE_ONLY","dispatch_ready":false,"GPU_calls":0,"framework_imports":0,"outcome_reads":0}')


if __name__ == '__main__': main()
