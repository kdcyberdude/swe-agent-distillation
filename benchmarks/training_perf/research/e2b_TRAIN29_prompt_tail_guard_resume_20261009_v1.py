"""Default-off guard for one continuous Gemma4/Triton prompt-tail query.

No actor, framework or GPU import. Existing sampler/q/RNG/replay guards are
reused verbatim; only the semantic phase test gains this source-proven case.
"""
import ast
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONTRACT = 'e2b_TRAIN29_continuous_Gemma4_Triton_M1_prompt_tail_v1'
WORKER = HERE / 'e2b_decode_graph_actor_worker_v2_resume_20261008.py'
ADMISSION = HERE / 'e2b_decode_graph_cycle_admission_resume_20261008.py'
SOURCE_PINS = {
    WORKER: '1cc21b65a54937206808e14c8fb36e93b5f882248c3e20ae04bb00d8a8111792',
    ADMISSION: '7cf9b32f39fe45c1fdb887f9d31066bea7376ecd0a21d6bc170d3ff05008f15d',
    ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py': '87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51',
    ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/cudagraph_dispatcher.py': '51f632753af729aeee6ce4a802d9d74b64f22eef02a524f36e2a24b07ef0cf63',
    ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/attention/backends/triton_attn.py': '1057663d110e1d5229495a799027b27277c1eca325d5b6780fa2259afbf58a1a',
    ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py': '16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3',
}
M1 = {'num_tokens': 1, 'num_reqs': 1, 'uniform': True,
      'has_lora': True, 'num_active_loras': 2}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def continuous_prompt_tail(forwards, index):
    if index == 0:
        return False
    previous, current = forwards[index - 1:index + 1]
    return (current['prompt_tokens'] - current['computed_tokens'] == 1
        and current['computed_tokens'] > 0 and current['descriptor'] == M1
        and previous['runtime_mode'] == 'NONE'
        and previous['prompt_tokens'] - previous['computed_tokens'] > 1
        and previous['descriptor'] is not None
        and previous['descriptor']['num_tokens'] > 1
        and previous['computed_tokens'] + previous['descriptor']['num_tokens'] == current['computed_tokens']
        and all(previous[key] == current[key] for key in
            ('request_id', 'prompt_tokens', 'num_reqs', 'lora_id', 'active_lora_ids')))


def function_source(path, name):
    source = path.read_text()
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(source, node)


def substitute(source, seams):
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique guard seam changed: ' + before)
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, 'Ambiguous guard inverse')
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, 'Original protected guard inverse differs')
    return changed


GUARD_SEAMS = (
    ("if arm=='eager' or prefill:",
     "if arm=='eager' or (prefill and not _continuous_prompt_tail(forwards,index)):"),
    ("any(f['computed_tokens']<f['prompt_tokens'] for f in forwards)",
     "any(f['computed_tokens']<f['prompt_tokens'] and f['runtime_mode']=='NONE' for f in forwards)"),
)
ADMISSION_SEAMS = (
    ('    from e2b_decode_graph_actor_worker_v2_resume_20261008 import check_observation\n',
     '    # Extract the frozen validator without importing an actor worker.\n'),
    ('    import inspect\n', '    # Frozen source extraction retains the original seed/count seams.\n'),
    ('code = inspect.getsource(check_observation)', 'code = _guard_source()'),
    ("namespace = {**check_observation.__globals__, '_actual_seed': seed}",
     "namespace = {**_guard_namespace(), '_actual_seed': seed}"),
)


def prepared(original=False):
    require(os.environ.get('E2B_GRAPH_CYCLE_WORKER') != '1', 'Parent/CPU guard only')
    require(all(sha(path) == digest for path, digest in SOURCE_PINS.items()),
            'Frozen native model/attention/dispatch or original guard changed')
    admission = importlib.import_module(ADMISSION.stem)
    guard = function_source(WORKER, 'check_observation')
    if not original:
        guard = substitute(guard, GUARD_SEAMS)
    source = substitute(function_source(ADMISSION, 'graph_observation'), ADMISSION_SEAMS)
    scope = {**vars(admission), '_guard_source': lambda: guard,
             '_guard_namespace': lambda: {'require': require, 'sha': sha, 'HERE': HERE,
                                         '_continuous_prompt_tail': continuous_prompt_tail}}
    exec(compile(source, str(__file__) + ':same-request-seed-q-graph-gates', 'exec'), scope)
    return scope['graph_observation']


def install(packet):
    """Explicit parent seam before collection; source-pinned packet required."""
    require(packet.get('graph_prompt_tail_contract') == CONTRACT
        and packet['source_sha256'].get(str(Path(__file__).resolve())) == sha(__file__),
        'Prospective prompt-tail protocol/source admission required')
    guard = prepared()
    admission = importlib.import_module(ADMISSION.stem)
    admission.normalized(packet)  # Original actor, graph, sampler and seed recipe.
    admission.graph_observation = guard


def verify_retained():
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN29_K6_collectors_resume_20261009_gpu0_v1'
    paths = [job / f'worker/cycle/attempt0/chat{i}.sampler.json' for i in range(2)]
    witnesses = [json.loads(json.loads(path.read_text())['response_utf8'])['results'][0]
                 for path in paths]
    native, candidate = prepared(True), prepared()
    runner = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'
    source = runner.read_text()
    node = next(n for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.FunctionDef) and n.name == '_is_uniform_decode')
    scope = {}; exec(compile(ast.get_source_segment(source, node), str(runner), 'exec'), scope)
    classify = scope['_is_uniform_decode']
    require(classify(1, 1, 1, 1) is True and classify(4096, 1, 4096, 1) is False,
            'Pinned native M1/chunk graph classifier differs')
    require(native(witnesses[0])['all_rng_calls_bound'], 'Original chat0 no longer passes')
    rejected = []
    def rejects(name, value, guard=candidate):
        try:
            guard(value)
        except ValueError as error:
            rejected.append({'case': name, 'error': str(error)})
        else:
            raise ValueError('Unexpected guard acceptance: ' + name)
    rejects('original_guard_rejects_actual_chat1_tail', witnesses[1], native)
    passed = [candidate(value) for value in witnesses]
    mutations = (
        ('bulk_prefill_FULL', lambda o: o['forwards'][1].update(computed_tokens=5343)),
        ('previous_bulk_prefill_FULL', lambda o: o['forwards'][0].update(runtime_mode='FULL')),
        ('discontinuous_previous_chunk', lambda o: o['forwards'][0].update(computed_tokens=1247)),
        ('wrong_M1_LoRA_descriptor', lambda o: o['forwards'][1]['descriptor'].update(num_active_loras=1)),
        ('missing_native_graph_entry', lambda o: o['wrappers'][1].update(entry_graph_existed=False)),
        ('missing_actual_native_replay', lambda o: o['wrappers'][1].update(actual_replay_calls=0)),
        ('different_captured_input_addresses', lambda o: o['wrappers'][1]['input_tensor_addresses'].update(positions=1)),
        ('wrong_request', lambda o: o['forwards'][1].update(request_id='different_request')),
        ('changed_original_sampling_seed', lambda o: o['RNG'][1]['before'][0].update(initial_seed=731732)),
        ('missing_sampler_restoration', lambda o: o.update(native_sampler_restored=False)),
        ('eager_arm_graph_tail', lambda o: o.update(arm='eager')),
    )
    for name, mutate in mutations:
        value = copy.deepcopy(witnesses[1]); mutate(value['decode_graph_observation'])
        rejects(name, value)
    value = copy.deepcopy(witnesses[1]); value['sampling_model_or_reward_arithmetic_changed'] = True
    rejects('sampling_or_q_arithmetic_changed', value)
    plan = HERE / 'e2b-next-TRAIN29-resume-20261009-admitted-plan-v1.json'
    packet = copy.deepcopy(json.loads(plan.read_text())['packet'])
    rejects('default_off_missing_prospective_contract', packet, install)
    packet['graph_prompt_tail_contract'] = CONTRACT
    rejects('missing_prospective_candidate_source_pin', packet, install)
    packet['source_sha256'][str(Path(__file__).resolve())] = sha(__file__)
    install(packet)  # CPU-only prospective metadata dry run, never job admission.
    admission = importlib.import_module(ADMISSION.stem)
    require(admission.graph_observation(witnesses[1]) == passed[1],
            'Explicit parent installation does not reach the actual guard')
    forwards = witnesses[1]['decode_graph_observation']['forwards']
    require(continuous_prompt_tail(forwards, 1) and not continuous_prompt_tail(forwards, 0),
            'Only the actual continuous tail can gain the exception')
    modules = [name for name in sys.modules if name == 'torch' or name.startswith('torch.')
               or name == 'vllm' or name.startswith('vllm.')]
    require(not modules, 'Framework imported during CPU semantic verification')
    return {'status': 'RETAINED_WITNESS_SEMANTIC_GUARD_PASS', 'contract': CONTRACT,
        'pinned_native_shape_classifier_M1_true_bulk4096_false': True,
        'native_chat0_pass': True, 'candidate_chat0_chat1_pass': passed, 'rejections': rejected,
        'explicit_install_seam_CPU_dry_run_pass': True,
        'source_pins': {str(p): d for p, d in SOURCE_PINS.items()},
        'retained_witness_pins': {str(p): sha(p) for p in paths},
        'entry_sha256': sha(__file__), 'GPU_calls': 0, 'framework_modules_loaded': modules,
        'actor_or_sampler_or_probability_arithmetic_changed': False,
        'new_episode_or_grade_or_reward_or_learner_update': False,
        'numerical_or_pilot_or_broader_quality_qualification': False,
        'complete_cycle_performance_qualification': False}


if __name__ == '__main__':
    from datetime import datetime, timezone
    result = verify_retained()
    result['refreshed_at_UTC'] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(result, indent=2, sort_keys=True))
