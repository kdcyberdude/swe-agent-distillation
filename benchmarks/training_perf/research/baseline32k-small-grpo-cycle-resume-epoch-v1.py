"""Continue the original K6 group without rebinding completed acting epochs.

Parent ownership, clocks, actor, math, Adam, export and restore remain original.
Every density witness is checked against its actual recorded worker identity.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import CodeType

HERE = Path(__file__).resolve().parent
POLICY_FIELDS = ('base_model', 'precision', 'config_sha256', 'policy_version', 'policy_checkpoint',
                 'base_checkpoint_sha256', 'snapshot_sha256', 'adapter_sha256', 'sampler_contract',
                 'head_dtype', 'arithmetic_mode', 'optimization_protocol')
SEEDS = list(range(731731, 731737))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy(identity):
    return {key: identity[key] for key in POLICY_FIELDS}


def pinned(ref):
    path = Path(ref['path'])
    require(path.is_absolute() and path.stat().st_size <= 32*2**20 and sha(path) == ref['sha256'],
            'Bounded immutable prefix metadata changed')
    return json.loads(path.read_text())


def prefix(packet):
    ref = packet['baseline_binding']['resume_epoch']['prefix']
    value = pinned(ref)
    require(value['schema'] == 'baseline32k_small_GRPO_actual_prefix01_epoch_resume_v1'
            and value['status'] == 'ACTUAL_PREFIX01_RETAINED_NATIVE_CLASSIFICATION_QUALIFIED'
            and value['completed_indices'] == [0, 1] and value['pending_indices'] == [2, 3, 4, 5]
            and value['seeds'] == packet['seeds'] == SEEDS and value['task_id'] == packet['task_id'] == 'fastapi_9425'
            and value['logical_cycle_id'] == packet['cycle_id']
            and value['common_policy'] == policy(packet['identity'])
            and value['old_epoch_closed_owned_cleanup_verified'] is True
            and value['learner_updates_dispatched_in_old_job'] == 0,
            'Only the actual closed same-policy task31 prefix may continue')
    for path, digest in value['required_source_sha256'].items():
        require(packet['source_sha256'].get(path) == digest and sha(path) == digest,
                'Prefix source absent from root-reviewed closure: '+path)
    require(packet['source_sha256'].get(ref['path']) == ref['sha256']
            and packet['source_sha256'].get(str(Path(__file__).resolve())) == sha(__file__),
            'Actual epoch helper and prefix manifest must be source-pinned')
    rows = [pinned(link) for link in value['records']]
    require(len(rows) == 2 and rows[0]['actor_identity'] == rows[1]['actor_identity'] == value['actual_old_actor_identity'],
            'Immutable prefix rows must retain their actual old actor epoch')
    for index, row in enumerate(rows):
        epoch_check(row, index, packet['identity'], packet['cycle_id'], value, rows)
    return value, rows


def epoch_check(raw, attempt, identity, cycle_id, value, rows):
    require(type(attempt) is int and 0 <= attempt < 6 and raw['attempt_index'] == attempt
            and raw['seed'] == SEEDS[attempt] and raw['cycle_id'] == cycle_id == value['logical_cycle_id']
            and raw['task_id'] == value['task_id'] and policy(raw['actor_identity']) == policy(identity) == value['common_policy'],
            'Original index/seed/task/cycle and common policy bytes must remain exact')
    if attempt < 2:
        require(raw == rows[attempt] and raw['actor_identity'] == value['actual_old_actor_identity'],
                'Earned old row cannot be modified or relabelled to a new worker')
    else:
        require(raw['actor_identity'] == identity, 'New suffix row must retain the actual current worker identity')
    return True


def code_identity(code):
    constants = tuple(code_identity(x) if isinstance(x, CodeType) else x for x in code.co_consts)
    return (code.co_code, constants, code.co_names, code.co_varnames, code.co_freevars,
            code.co_cellvars, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_flags, code.co_exceptiontable)


def validator_source(tree):
    original = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_group')
    node = copy.deepcopy(original)
    target = ast.dump(ast.parse("raw['actor_identity']==identity", mode='eval').body)
    counts = {'epoch': 0, 'density': 0}

    class Change(ast.NodeTransformer):
        def visit_Compare(self, expression):
            if ast.dump(expression) == target:
                counts['epoch'] += 1
                return ast.copy_location(ast.parse("_resume_epoch_check(raw, attempt, identity, document['cycle_id'])", mode='eval').body, expression)
            return self.generic_visit(expression)

        def visit_Call(self, expression):
            expression = self.generic_visit(expression)
            if isinstance(expression.func, ast.Name) and expression.func.id == 'validate_observed_density':
                keyword = next(k for k in expression.keywords if k.arg == 'identity')
                require(ast.dump(keyword.value) == ast.dump(ast.Name(id='identity', ctx=ast.Load())),
                        'Original per-call density identity seam changed')
                keyword.value = ast.parse("raw['actor_identity']", mode='eval').body
                counts['density'] += 1
            return expression

    node = ast.fix_missing_locations(Change().visit(node))
    require(counts == {'epoch': 1, 'density': 1}, 'Exactly two actual epoch validator seams required')
    return original, node, counts


def bind_core(api, packet):
    value, rows = prefix(packet)
    ref = packet['baseline_binding']['resume_epoch']['prefix']
    facade = api.validate_group.func
    private = facade.__globals__['_private']()
    scope = private.__dict__
    if '_resume_epoch_prefix_sha256' in scope:
        require(scope['_resume_epoch_prefix_sha256'] == ref['sha256'], 'Cached core bound to another prefix')
        return api
    original, changed, _ = validator_source(facade.__globals__['original_tree']())
    namespace = {}
    exec(compile(ast.Module(body=[original], type_ignores=[]), __file__+':original-validator', 'exec'), namespace)
    require(code_identity(namespace['validate_group'].__code__) == code_identity(private.validate_group.__code__),
            'Actual cached private validator differs from the pinned original source')
    scope['_resume_epoch_check'] = lambda raw, attempt, identity, cycle_id: epoch_check(raw, attempt, identity, cycle_id, value, rows)
    exec(compile(ast.Module(body=[changed], type_ignores=[]), __file__+':actual-row-epoch-validator', 'exec'), scope)
    scope['_resume_epoch_prefix_sha256'] = ref['sha256']
    original_cycle = api.full_cycle

    def full_cycle(**kwargs):
        result = original_cycle(**kwargs)
        result['current_job_cycle_wall_seconds'] = result['complete_wall_seconds']
        result['complete_wall_seconds_scope'] = 'current_job_only_excludes_old_failed_parent_regrade_and_scheduling_gap'
        result['whole_logical_cycle_wall_seconds'] = None
        result['new_tool_attempts'] = 4
        result['resume_epoch'] = {'prefix': ref, 'retained_indices': [0, 1], 'new_indices': [2, 3, 4, 5],
            'logical_group_attempts': 6, 'actual_old_actor_identity': value['actual_old_actor_identity'],
            'actual_current_actor_identity': kwargs['identity'],
            'original_failed_parent_seconds': value['original_failed_parent_seconds'],
            'native_regrade_seconds': value['native_regrade_seconds'],
            'scope': 'Original six attempts counted once across actual epochs. Current-job cycle time excludes the old failed parent/regrade/scheduling gap; whole-cycle denominator needs a joined readout.'}
        return result

    api.full_cycle = full_cycle
    return api


def bind_parent(runtime, packet):
    value, rows = prefix(packet)
    original = runtime.Parent._collect

    def collect(parent, index, identity, cycle_id):
        if index >= 2:
            return original(parent, index, identity, cycle_id)
        parent.gate()
        row = rows[index]
        epoch_check(row, index, identity, cycle_id, value, rows)
        receipt = parent.output/f'retained-attempt{index}-use.json'
        with receipt.open('x') as stream:
            json.dump({'record': value['records'][index], 'attempt_index': index,
                       'recollected': False, 'identity_rebound': False,
                       'actual_recorded_actor_identity': row['actor_identity']}, stream, indent=2)
            stream.write('\n')
        return row

    runtime.Parent._collect = collect
    return runtime


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"prefix_recollected":false}')
