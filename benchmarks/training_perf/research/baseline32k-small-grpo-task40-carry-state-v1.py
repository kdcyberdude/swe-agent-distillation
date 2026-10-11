"""Default-off exact zero-skip state carry before the next original K6 update.

Uses the unchanged native restore, with the prior actual identity/cycle. The
new group keeps its actual task40 identity and may never consume task31 again.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import CodeType, FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKER = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN31-fullcycle-v4/worker'
PHASE = HERE/'e2b_full_cycle_learner_v3.py'
PHASE_SHA = '35ce78cf3b22876e080a0431000670ab2a1deb84131f193591970d7ddb71ad2b'
OLD_CYCLE = 'baseline32k_small_TRAIN31_K6_deadline360_20261011_v3'
OLD_GROUP = 'a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9'
ADAPTER = 'd8e5d03a9e7455840d54879ebba2b482668ebb26e90601f96eb0fc77c8a729e4'
RESUME_SHA = 'ce9d903445ef8e9be72d350110eb530449b1dac7edc3e6b57763733c462c8c35'
POLICY_FIELDS = ('base_model', 'precision', 'config_sha256', 'policy_version', 'policy_checkpoint',
                 'base_checkpoint_sha256', 'adapter_sha256', 'sampler_contract', 'head_dtype',
                 'arithmetic_mode', 'optimization_protocol')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return {'path': str(path), 'sha256': sha(path)}


def prior_binding():
    """CPU metadata only; root pins these references in its fresh source closure."""
    paths = {'runtime_packet': WORKER/'runtime-packet.json', 'update': WORKER/'update/learner-result.json',
             'restore': WORKER/'restore/learner-result.json', 'parent': WORKER/'full-cycle-parent.json'}
    docs = {key: json.loads(path.read_text()) for key, path in paths.items()}
    packet, update, restore, parent = (docs[k] for k in ('runtime_packet', 'update', 'restore', 'parent'))
    require(packet['task_id'] == 'fastapi_9425' and packet['cycle_id'] == OLD_CYCLE
            and parent['status'] == 'full_cycle_pass' and not parent['cleanup_errors']
            and update['optimizer_steps'] == restore['optimizer_steps'] == 0
            and update['zero_variance_group'] is True and update['objective'] == 0
            and update['audit']['actual_loss_diagnostics']['status'] == 'zero_variance_skip_no_backward'
            and update['audit']['prepared_group_sha256'] == OLD_GROUP
            and update['adapter_sha256'] == restore['adapter_sha256'] == packet['identity']['adapter_sha256'] == ADAPTER
            and restore['adam_restored'] is True and restore['rank_rng_restored'] is True
            and restore['fresh_process'] is True
            and update['resume'] == {'path': str(WORKER/'update/resume.pt'), 'sha256': RESUME_SHA},
            'Only the exact closed unchanged-adapter task31 zero-step skip can carry')
    return {'schema': 'baseline32k_small_GRPO_prior_zero_skip_state_v1', 'task_id': 'fastapi_9425',
            'cycle_id': OLD_CYCLE, 'identity': packet['identity'], 'optimizer_steps': 0,
            'consumed_group_sha256': OLD_GROUP, 'adapter_sha256': ADAPTER, 'resume': update['resume'],
            'refs': {key: link(path) for key, path in paths.items()},
            'carry_source': link(Path(__file__).resolve()),
            'scope': 'Continuation of optimizer/RNG/consumed state only; no reused actor row or learner update; numerical qualification remains held.'}


def gate(packet):
    value = packet['baseline_binding']['prior_zero_skip']
    require(value == prior_binding() and packet['task_id'] == 'rich_3468' and packet['cycle_id'] != OLD_CYCLE,
            'Fresh task40 group and exact closed skip references required')
    require(all(packet['identity'][key] == value['identity'][key] for key in POLICY_FIELDS)
            and packet['identity']['snapshot_sha256'] != value['identity']['snapshot_sha256'],
            'Only task snapshot and actual actor ownership may change across the zero skip')
    for ref in (*value['refs'].values(), value['carry_source'], value['resume']):
        require(packet['source_sha256'].get(ref['path']) == ref['sha256'],
                'Prior state is absent from root-reviewed source closure: '+ref['path'])
    return value


def carry(api, policy, optimizer, packet, args):
    value = gate(packet)
    require(sha(value['resume']['path']) == value['resume']['sha256'], 'Closed prior resume bytes changed')
    current_group = sha(args.group)
    require(current_group != OLD_GROUP, 'Consumed task31 group cannot be trained again')
    steps = api.restore_resume(policy, optimizer, value['resume']['path'],
                               identity=value['identity'], cycle_id=value['cycle_id'])
    consumed = getattr(optimizer, '_e2b_consumed_groups', None)
    require(steps == 0 and consumed == [OLD_GROUP] and current_group not in consumed,
            'Native restore must carry the exact zero-step state and consumed task31 marker')
    receipt = {'schema': 'baseline32k_small_GRPO_actual_prior_skip_state_carry_v1',
               'prior': value, 'new_task_id': packet['task_id'], 'new_cycle_id': packet['cycle_id'],
               'new_group_sha256': current_group, 'restored_optimizer_steps': steps,
               'consumed_groups_before_new_update': consumed, 'unchanged_native_restore': True,
               'old_group_retrained': False, 'new_group_identity_rebound': False,
               'scope': 'Restore/hash overhead remains in the original update-phase elapsed time.'}
    with (args.output/'prior-skip-carry.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')


def phase_source():
    require(sha(PHASE) == PHASE_SHA, 'Immutable original learner phase changed')
    source = PHASE.read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == '_run_admitted')
    original = ast.get_source_segment(source, node)
    before = '        result = api.train_one_group(policy, rollouts, optimizer, prepared_sha256=sha(args.group))'
    after = '        _carry_prior_skip(api, policy, optimizer, packet, args)\n'+before
    require(original.count(before) == 1, 'One original update seam required')
    changed = original.replace(before, after, 1)
    require(changed.count(after) == 1 and changed.replace(after, before, 1) == original,
            'Whole original learner function inverse failed')
    ast.parse(changed)
    return original, changed


def code_identity(code):
    return (code.co_code, tuple(code_identity(x) if isinstance(x, CodeType) else x for x in code.co_consts),
            code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars, code.co_argcount,
            code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags, code.co_exceptiontable)


def bind(learner, packet):
    gate(packet)
    binding = (packet['cycle_id'], packet['baseline_binding']['prior_zero_skip'])
    if hasattr(learner, '_task40_prior_skip_binding'):
        require(learner._task40_prior_skip_binding == binding, 'Learner already bound to another continuation')
        return learner
    previous = learner.prepared
    original_source, changed_source = phase_source()
    source = PHASE.read_text()
    require(source.count(original_source) == 1, 'One complete original phase function required')
    def function_code(code):
        values = [value for value in compile(code, str(PHASE), 'exec').co_consts
                  if isinstance(value, CodeType) and value.co_name == '_run_admitted']
        require(len(values) == 1, 'One compiled original phase function required')
        return values[0]
    original_code = function_code(source)
    changed_code = function_code(source.replace(original_source, changed_source, 1))

    def prepared():
        phase = previous()
        old = phase._run_admitted
        require(code_identity(old.__code__) == code_identity(original_code),
                'Actual imported learner function differs from immutable original')
        scope = old.__globals__
        scope['_carry_prior_skip'] = carry
        phase._run_admitted = scope['_run_admitted'] = FunctionType(changed_code, scope, old.__name__,
                                                                 old.__defaults__, old.__closure__)
        return phase

    learner.prepared = prepared
    learner._task40_prior_skip_binding = binding
    return learner


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"prior_state_restored":false}')
