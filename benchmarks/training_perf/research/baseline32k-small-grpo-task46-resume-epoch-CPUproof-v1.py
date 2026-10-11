"""CPU metadata/source proof; no real prefix, density, actor or authority reads."""
import ast
import copy
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
OUT = HERE/'baseline32k-small-grpo-task46-resume-epoch-CPUproof-v1.json'
resource.setrlimit(resource.RLIMIT_AS, (512*1024*1024, 512*1024*1024))
assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
began = time.monotonic()
checks = []


def check(ok, name):
    if not ok:
        raise AssertionError(name)
    checks.append(name)


def reject(call, name):
    try:
        call()
    except ValueError:
        checks.append(name)
    else:
        raise AssertionError(name)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


leaf = HERE/'baseline32k-small-grpo-task46-resume-epoch-v1.py'
adapter = load(leaf, 'metadata_only_task46_epoch_leaf')
m = adapter.module()
check(adapter.module() is m, 'One cached private epoch module')
check(m.__file__ == str(leaf), 'Actual leaf path is required in runtime source closure')
changed = adapter.source()
inverse = changed
for before, after in reversed(adapter.EDITS):
    inverse = inverse.replace(after, before, 1)
check(inverse == adapter.SOURCE.read_text(), 'Complete10 metadata edits invert to frozen original helper')
check(m.SEEDS == list(range(731731, 731737)), 'Six original seeds unchanged')
original_tree = ast.parse(adapter.SOURCE.read_text())
changed_tree = ast.parse(changed)
original_functions = {n.name: n for n in original_tree.body if isinstance(n, ast.FunctionDef)}
changed_functions = {n.name: n for n in changed_tree.body if isinstance(n, ast.FunctionDef)}
for name in ('require', 'sha', 'policy', 'pinned', 'code_identity', 'validator_source'):
    check(ast.dump(original_functions[name]) == ast.dump(changed_functions[name]),
          'Original '+name+' body unchanged')

# RAM-only identity fixtures exercise boundary mechanics, not GRPO payloads.
identity = {field: 'CPU_METADATA_ONLY_'+field for field in m.POLICY_FIELDS}
identity.update(worker_PID='CPU_NEW', GPU_UUID='CPU_NEW_UUID')
old = dict(identity, worker_PID='CPU_OLD', GPU_UUID='CPU_OLD_UUID')
value = dict(logical_cycle_id='CPU_METADATA_ONLY_CYCLE', task_id='requests_7309',
             common_policy=m.policy(identity), actual_old_actor_identity=old,
             original_failed_parent_seconds=753.1500396570009, native_regrade_seconds=4.059,
             records=[dict(path='CPU_METADATA_ONLY_ROW_'+str(i), sha256='CPU_ONLY') for i in range(5)])
rows = [dict(attempt_index=i, seed=m.SEEDS[i], cycle_id=value['logical_cycle_id'],
             task_id=value['task_id'], actor_identity=old) for i in range(5)]
for i, row in enumerate(rows):
    check(m.epoch_check(row, i, identity, value['logical_cycle_id'], value, rows),
          'Exact RAM old index'+str(i)+' accepted without identity rebinding')
fresh = dict(attempt_index=5, seed=m.SEEDS[5], cycle_id=value['logical_cycle_id'],
             task_id=value['task_id'], actor_identity=identity)
check(m.epoch_check(fresh, 5, identity, value['logical_cycle_id'], value, rows),
      'Only RAM suffix5 uses new current worker identity')
reject(lambda: m.epoch_check(dict(rows[4], actor_identity=identity), 4, identity,
                            value['logical_cycle_id'], value, rows), 'Old4 identity rebinding rejected')
reject(lambda: m.epoch_check(dict(fresh, actor_identity=old), 5, identity,
                            value['logical_cycle_id'], value, rows), 'New5 old identity rejected')
reject(lambda: m.epoch_check(dict(rows[0], seed=m.SEEDS[1]), 0, identity,
                            value['logical_cycle_id'], value, rows), 'Changed original seed rejected')
reject(lambda: m.epoch_check(dict(rows[0], task_id='fastapi_9425'), 0, identity,
                            value['logical_cycle_id'], value, rows), 'Wrong actual task rejected')
changed_policy = dict(identity, adapter_sha256='CHANGED')
reject(lambda: m.epoch_check(rows[0], 0, changed_policy, value['logical_cycle_id'], value, rows),
       'Different current policy rejected')

# Source-only actual native core construction imports no framework or model.
core_path = HERE/'baseline32k-small-grpo-core-v1.py'
core = load(core_path, 'original_source_only_core')
api = core.create(enabled=True)
facade = api.validate_group.func
private = facade.__globals__['_private']()
tree = facade.__globals__['original_tree']()
original, modified, counts = m.validator_source(tree)
namespace = {}
exec(compile(ast.Module(body=[original], type_ignores=[]), 'source_only_original', 'exec'), namespace)
check(m.code_identity(namespace['validate_group'].__code__) == m.code_identity(private.validate_group.__code__),
      'Actual cached native validator matches earned original code identity')
check(counts == {'epoch': 1, 'density': 1}, 'Exactly original two row-epoch/density identity seams')
check("identity=raw['actor_identity']" in ast.unparse(modified), 'Density receives actual recorded row identity')
check('_resume_epoch_check(raw, attempt, identity' in ast.unparse(modified),
      'Original actual cached validator routes per-row epoch check')

# Only the prefix loader is RAM-stubbed; there is no packet authority or file.
packet = {'baseline_binding': {'resume_epoch': {'prefix': {'path': 'CPU_ONLY', 'sha256': 'CPU_ONLY'}}}}
real_prefix = m.prefix
m.prefix = lambda _packet: (value, rows)
original_cycle = api.full_cycle
api.full_cycle = lambda **kwargs: dict(complete_wall_seconds=1.0)
m.bind_core(api, packet)
bound_validator = private.validate_group
bound_cycle = api.full_cycle
m.bind_core(api, packet)
check(api.full_cycle is bound_cycle and private.validate_group is bound_validator,
      'Core/whole-cycle prefix wrapper binds exactly once')
cycle = api.full_cycle(identity=identity)
check(cycle['new_tool_attempts'] == 1 and cycle['resume_epoch']['retained_indices'] == list(range(5))
      and cycle['resume_epoch']['new_indices'] == [5] and cycle['whole_logical_cycle_wall_seconds'] is None,
      'Current-job-only receipt preserves1newattempt and unknown joined wholecycle wall')
check(cycle['current_job_cycle_wall_seconds'] == 1.0
      and cycle['resume_epoch']['actual_old_actor_identity'] == old
      and cycle['resume_epoch']['actual_current_actor_identity'] == identity,
      'Actual old/new epochs remain separate in receipt')

dispatched = []
class Parent:
    def _collect(self, index, identity, cycle_id):
        dispatched.append(index)
        return fresh
    def gate(self):
        self.gates += 1

runtime = SimpleNamespace(Parent=Parent)
m.bind_parent(runtime, packet)
with tempfile.TemporaryDirectory(prefix='task46-CPU-metadata-only-') as directory:
    parent = Parent(); parent.output = Path(directory); parent.gates = 0
    for i in range(5):
        check(parent._collect(i, identity, value['logical_cycle_id']) is rows[i],
              'Actual Parent callback returns exact retained RAM row'+str(i))
    check(parent._collect(5, identity, value['logical_cycle_id']) is fresh and dispatched == [5]
          and parent.gates == 5, 'Actual Parent callback dispatches only5 and gates all retained uses')
    check(len(list(parent.output.iterdir())) == 5, 'Five distinct retained-use metadata receipts')
m.prefix = real_prefix
check(not any(name.split('.')[0] in ('torch', 'transformers', 'numpy', 'pynvml', 'vllm') for name in sys.modules),
      'No framework/model/GPU imports throughout actual source construction')
check(time.monotonic()-began < 30, 'CPU proof30s bound')
pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (leaf, adapter.SOURCE, core_path, HERE/'e2b_offpolicy_cycle_core_v2.py',
         HERE/'e2b_offpolicy_cycle_core_v1.py', HERE/'e2b-grpo-full-cycle-entry-v5.py', Path(__file__).resolve())}
result = dict(schema='baseline32k_small_GRPO_task46_prefix04_source_CPUproof_v1', passed=True,
              checks=checks, source_sha256=pins, seconds=time.monotonic()-began, CPU_affinity=[44],
              peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              metadata_fixture='Explicit RAM-only mechanics; no real prefix/rollout/density/reward evidence read or assigned',
              prefix_file_or_authority_created=False, source_inverse_verified=True,
              actual_cached_validator_source_identity_verified=True,
              GPU_Docker_framework_calls=0, model_episode_density_payload_reads=0,
              root_admission=False, real_prefix_review_passed=False, qualification=False,
              prerequisites=['Root actual immutable rows0-3 + recovered4 source/terminal/nativegrade/density join',
                             'Samepolicy and logicalcycle10 with actual old PID/currentq retained',
                             'Root cached core + parent + learner all bind this same leaf once',
                             'Carry prior31/40/43 original resume once; no failed10 Adam state',
                             'Fresh root source closure and original60s authority immediately before ready dispatch'])
OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
print(json.dumps(dict(passed=True, checks=len(checks), seconds=result['seconds'], bytes=OUT.stat().st_size,
                     proof_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))
