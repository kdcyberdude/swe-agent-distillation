"""Source-only TRAIN stable-policy epoch assembly; default off, no dispatch route."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'grpo31_base_epoch_group_resume_20261008.py'
ORIGINAL_SHA = '43a7b1527da1875691043af27e6852b5bba2e64b215069d36a6870ce606155fe'
PRESPEC = HERE / 'grpo31-base-remaining-independent-TRAIN-K6-persistent-resume-20261008-prespec-v2.json'
PRESPEC_SHA = 'c84b08fc05460ed3b91948b10ac6a883160551d104666e263b3bbdd76b838c49'
KIND = 'grpo31_TRAIN_stable_policy_epoch_group_v1'


def source_namespace():
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise ValueError('Frozen original typed BASE assembly changed')
    tree = ast.parse(ORIGINAL.read_text())
    names = ('require', 'digest', 'epoch_identity', 'validate_attempt', 'records', 'assemble')
    functions = [copy.deepcopy(node) for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    original = copy.deepcopy(functions)
    assemble = next(node for node in functions if node.name == 'assemble')
    seam = 0
    for node in ast.walk(assemble):
        if isinstance(node, ast.For):
            for index, statement in enumerate(node.body):
                if ast.unparse(statement) == "require(identity not in epochs, 'A closed service epoch may not be rebound or counted twice')":
                    node.body[index] = ast.parse('stable_epoch_gate(exports[:index + 1])').body[0]
                    seam += 1
    if seam != 1:
        raise ValueError('Exactly one explicit owner-reuse provenance seam required')
    inverse = copy.deepcopy(functions)
    for node in ast.walk(next(node for node in inverse if node.name == 'assemble')):
        if isinstance(node, ast.For):
            for index, statement in enumerate(node.body):
                if ast.unparse(statement) == 'stable_epoch_gate(exports[:index + 1])':
                    node.body[index] = ast.parse("require(identity not in epochs, 'A closed service epoch may not be rebound or counted twice')").body[0]
    if ast.dump(ast.Module(body=inverse, type_ignores=[]), include_attributes=False) != ast.dump(ast.Module(body=original, type_ignores=[]), include_attributes=False):
        raise ValueError('Original validation/action density/record/assembly arithmetic changed')
    namespace = {'hashlib': hashlib, 'json': json, 'ast': ast, 'math': __import__('math'), 'Path': Path,
        'SEEDS': list(range(2026092900, 2026092906)), 'BASE': Path('gemma-4-31b-it-qat-w4a16-ct'),
        'CHECKPOINT': 'kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2',
        'stable_epoch_gate': stable_epoch_gate}
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(ORIGINAL), 'exec'), namespace)
    return namespace


def stable_epoch_gate(exports):
    """Retain actual repeated owners without inventing resets or reopening epochs."""
    first_binding = {}; previous = None; closed = set()
    for export in exports:
        binding = export['binding']
        owners = [binding[name]['original_service_owner'] for name in ('acting', 'summary')]
        if owners[0] == owners[1]:
            raise ValueError('ACTING and SUMMARY require distinct actual owners')
        identity = json.dumps(owners, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if previous is not None and identity != previous:
            closed.add(previous)
        if identity in closed:
            raise ValueError('A closed actual epoch cannot be reopened for a later prescribed attempt')
        if identity in first_binding and binding != first_binding[identity]:
            raise ValueError('Repeated actual owner must retain the entire immutable binding')
        first_binding.setdefault(identity, copy.deepcopy(binding)); previous = identity
    return len(first_binding)


def assemble(exports, spec):
    if hashlib.sha256(PRESPEC.read_bytes()).hexdigest() != PRESPEC_SHA:
        raise ValueError('Independently prescribed TRAIN task/group changed')
    prespec = json.loads(PRESPEC.read_text())
    if spec['instance_id'] != prespec['instance_id'] or spec['policy'] != {key: prespec['policy'][key] for key in ('version', 'alias', 'checkpoint')}:
        raise ValueError('Only independently prescribed task#6 with the unchanged initial BASE policy')
    if spec['base_checkpoint_sha256'] != prespec['policy']['base_checkpoint_sha256']:
        raise ValueError('Same full original BASE checkpoint required')
    namespace = source_namespace()
    epoch_count = stable_epoch_gate(exports)
    group = namespace['assemble'](exports, spec)
    epochs = []; indices = {}; per_attempt = []
    for index, export in enumerate(exports):
        identity = namespace['digest'](namespace['epoch_identity'](export['binding']))
        if identity not in indices:
            indices[identity] = len(epochs)
            epochs.append({'epoch_index': len(epochs), 'owner_epoch_sha256': identity,
                'binding_sha256': export['binding_sha256'], 'binding': copy.deepcopy(export['binding']), 'attempt_indices': []})
        epochs[indices[identity]]['attempt_indices'].append(index)
        per_attempt.append({'attempt_index': index, 'seed': namespace['SEEDS'][index],
            'actual_epoch_index': indices[identity], 'binding_sha256': export['binding_sha256']})
    complete = len(exports) == 6
    group.update(schema=KIND,
        status='COMPLETE_TRAIN_STABLE_POLICY_EPOCH_BINDING_ONLY' if complete else 'PARTIAL_TRAIN_STABLE_POLICY_EPOCH_BINDING_ONLY',
        actual_epoch_count=epoch_count, actual_policy_epochs=epochs, per_attempt_actual_epoch=per_attempt,
        shared_unchanged_owner_explicitly_permitted=True, no_fake_owner_reset=True,
        independently_prescribed_TRAIN_group={'path': str(PRESPEC), 'sha256': PRESPEC_SHA},
        learner_handoff_source_facade_ready=False, native_backward_or_fit_qualification_inherited=False,
        independent_whole_policy_forward_qualified=False, summary_density_qualified=False)
    return group


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print('{"status":"DEFAULT_OFF","source_assembly_only":true,"dispatch_ready":false,"GPU_calls":0,"framework_imports":0,"outcome_reads":0}')


if __name__ == '__main__': main()
