"""One-core stdlib admission/source proof; never loads a policy or operands."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'e2b_graph_cycle_resume_fullmodel_memory_resume_20261008.py'
PREP = HERE / 'e2b-graph-cycle-resume-fullmodel-memory-resume-20261008-preparation-v1.json'


def run():
    began = time.monotonic()
    assert len(os.sched_getaffinity(0)) == 1
    spec = importlib.util.spec_from_file_location('fullmodel_memory_source', WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    plan = json.loads(PREP.read_text())
    checks = []
    def check(name, ok):
        assert ok, name
        checks.append({'name': name, 'passed': True})
    def reject(name, p, env=None, affinity=None):
        try:
            worker.admit(p, env or {'CUDA_VISIBLE_DEVICES': worker.UUID}, affinity or {45})
        except (ValueError, KeyError):
            check(name, True)
        else:
            check(name, False)
    reject('default-off preparation before framework', plan)
    actual = copy.deepcopy(plan)
    actual.update(dispatch_allowed=True, default_off=False)
    worker.admit(actual, {'CUDA_VISIBLE_DEVICES': worker.UUID}, {45})
    check('actual-contract immutable admission succeeds without framework', True)
    for key, value in [('default_off', True), ('physical_GPU', 1), ('UUID', 'foreign'),
                       ('genuine_GRPO_update_or_quality_claim', True), ('partial_group_rewards', [0, 0, 0, 1])]:
        changed = copy.deepcopy(actual); changed[key] = value
        reject('reject ' + key, changed)
    for key, value in [('full_tokens', 8192), ('prompt_tokens', 8192), ('action_tokens', 0),
                       ('CPU_threads', 2), ('host_RAM_bytes', 32*2**30), ('GPU_added_cap_MiB', 32768),
                       ('head_action_chunk_size', 64), ('optimizer_steps', 1),
                       ('original_learner8192_guard_modified', True)]:
        changed = copy.deepcopy(actual); changed['policy'][key] = value
        reject('reject changed policy ' + key, changed)
    reject('reject more than one inherited CPU', actual, affinity={44, 45})
    reject('reject foreign CUDA visibility', actual, env={'CUDA_VISIBLE_DEVICES': '0,1'})
    for name in ('record', 'initial_adapter', 'earned_record_readout'):
        changed = copy.deepcopy(actual); changed[name]['sha256'] = '0'*64
        reject('reject changed ' + name, changed)
    changed = copy.deepcopy(actual); changed['source_sha256'][str(WORKER)] = '0'*64
    reject('reject changed source', changed)
    changed = copy.deepcopy(actual); changed['checkpoint_identity']['stat'][1] += 1
    reject('reject checkpoint recycled inode identity', changed)
    changed = copy.deepcopy(actual); changed['checkpoint_identity']['header_sha256'] = '0'*64
    reject('reject checkpoint header', changed)
    changed = copy.deepcopy(actual); next(iter(changed['runtime_source_sha256'].values()))['sha256'] = '0'*64
    reject('reject installed model runtime source', changed)
    raw = WORKER.read_text(); tree = ast.parse(raw)
    top_imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    check('no top-level framework/model/GPU imports', all(
        all(not a.name.startswith(('torch','triton','transformers','numpy')) for a in n.names)
        if isinstance(n, ast.Import) else not (n.module or '').startswith(('torch','triton','transformers','numpy'))
        for n in top_imports))
    check('sole original factory and adapter loader', raw.count("native.make_policy(device='cuda:0')") == 1
          and raw.count('loader.load_adapter(') == 1 and 'optim.' not in raw and 'optimizer.step' not in raw)
    check('unchanged full scores and unit VJP', 'native.score_selected_actions(model, segment, chunk_size=128)' in raw
          and 'incoming = torch.ones_like(scores)' in raw
          and 'torch.autograd.grad(scores, tuple(p for _, p in trainables), grad_outputs=incoming)' in raw)
    context = next(n for n in ast.walk(tree) if isinstance(n, ast.With)
        and any(isinstance(item.context_expr, ast.Call) and ast.unparse(item.context_expr.func) == 'native.arithmetic_context' for item in n.items))
    body = ast.unparse(context)
    check('native precision context spans body/checkpoint/head backward',
          'native.score_selected_actions' in body and 'torch.autograd.grad' in body)
    check('whole load/reservation/forward/backward allocator peaks retained', all(x in raw for x in
        ('model_load_peak_allocated', 'loaded_peak_allocated', 'forward_peak_allocated', 'whole_worker_peak_allocated_bytes')))
    check('future moment reservation persists without Adam construction',
          raw.index('future_moments_reservation.zero_()') < raw.index('torch.autograd.grad')
          < raw.index('require(future_moments_reservation.numel()') and 'del future_moments' not in raw)
    check('full actual 10152 IDs and original 512 mask no truncation',
          "segment_raw = record['segments'][7]" in raw and '[False] * 9640 + [True] * 512' in raw
          and 'input_ids][:8192' not in raw)
    check('original actual learner8192 source unchanged', worker.sha(HERE/'e2b_offpolicy_admission_v1.py')
          == plan['source_sha256'][str(HERE/'e2b_offpolicy_admission_v1.py')])
    check('real group/reward/sampling never called', all(x not in raw for x in
          ('train_one_group(', 'clipped_grpo_loss(', 'collect_attempt(', 'requests.', 'urllib.request')))
    proc = subprocess.run([sys.executable, str(WORKER)], check=True, capture_output=True,
                          text=True, timeout=5, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    check('default-off CLI no framework/CUDA', json.loads(proc.stdout) ==
          {'dispatch_allowed': False, 'GPU_calls': 0, 'framework_imports': 0})
    return {'schema': 'e2b_graph_actual10152_fullmodel_memory_CPU_source_proof_v1', 'status': 'PASS',
            'worker_sha256': worker.sha(WORKER), 'proof_source_sha256': worker.sha(__file__),
            'policy': worker.POLICY, 'checks_count': len(checks), 'checks': checks,
            'framework_or_model_or_GPU_or_HTTP_calls': 0,
            'actual_record_payload_parsed': False, 'actual_record_and_adapter_SHA_checked': True,
            'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic()-began,
            'maximum_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'qualification': 'Only admission/source/lifetime wiring; actual full-model memory/VJP not executed.'}

if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
