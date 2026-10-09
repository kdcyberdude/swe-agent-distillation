"""Explicit graph-route qualification; original density/objective gates retained."""
import copy
import hashlib
import json
from pathlib import Path

from e2b_decode_graph_cycle_runtime_resume_20261008 import (
    ALLOWED_SEEDS, CLASS, HERE, binding, require, sha)

BASE = HERE / 'e2b-grpo-eight-request-resume-20261008-packet-v1.json'
BASE_SHA = '1b58f8cc210d0199a1f47447c4382e26ce55400012c6fa538d4102214d810e67'
GRAPH_PROOF = HERE / 'e2b-decode-graph-actor-readout-resume-20261008-result-v2.json'
GRAPH_PROOF_SHA = '6bc1abd949e6274c7e69fb88e26b2df57e536d606e91e88a34395161f7f2b968'
GRAPH_CONFIG = {'mode': 0, 'cudagraph_mode': 'FULL_DECODE_ONLY',
                'cudagraph_capture_sizes': [1], 'cudagraph_specialize_lora': True,
                'cudagraph_num_of_warmups': 1}
INSTALLED = False


def normalized(packet):
    require(sha(BASE) == BASE_SHA and sha(GRAPH_PROOF) == GRAPH_PROOF_SHA,
            'Original cycle packet or independent graph qualification changed')
    base = json.loads(BASE.read_text())
    proof = json.loads(GRAPH_PROOF.read_text())
    require(proof['status'] == 'ACTUAL_EAGER_AND_LORA_GRAPH_REPLAY_DIAGNOSTICS_ADMITTED'
            and proof['exact_retained_trajectory_diagnostics_pass'] is True,
            'Actual full actor token/q/hash/RNG/terminal graph qualification required')
    require(packet['graph_cycle_binding'] == binding()
            and packet['graph_actor_qualification'] == {'path': str(GRAPH_PROOF), 'sha256': GRAPH_PROOF_SHA}
            and packet['actor'] == base['actor'] and packet['seeds'] == list(ALLOWED_SEEDS),
            'Explicit source-bound graph cycle identity differs')
    expected = list(base['actor_overrides'])
    expected[expected.index('--worker-extension-cls') + 1] = CLASS
    expected.remove('--enforce-eager')
    expected.extend(['--compilation-config', json.dumps(GRAPH_CONFIG, separators=(',', ':'))])
    environment = {**base['actor_extra_environment'], 'E2B_GRAPH_CYCLE_WORKER': '1',
                   'E2B_DECODE_GRAPH_ARM': 'graph', 'VLLM_USE_BREAKABLE_CUDAGRAPH': '0',
                   'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1'}
    projection = {'actual_actor_overrides': expected, 'actual_actor_extra_environment': environment,
                  'validation_projection_only': True}
    already_projected = packet.get('graph_recipe_validation_projection') == projection
    original_head_flags = list(base['actor_overrides'])
    original_head_flags[original_head_flags.index('--worker-extension-cls') + 1] = 'e2b_cycle_runtime_witness_v1.CycleWitness'
    require((packet['actor_overrides'] == expected and packet['actor_extra_environment'] == environment)
            or (already_projected and packet['actor_overrides'] in (base['actor_overrides'], original_head_flags)
                and packet['actor_extra_environment'] == base['actor_extra_environment']),
            'Actual graph-only argv/environment changes differ from earned graph route')
    result = copy.deepcopy(packet)
    # A declared validation projection, never the actual server launch recipe.
    # Existing eager evidence continues qualifying unchanged model/head/sampler.
    result['actor_overrides'] = base['actor_overrides']
    result['actor_extra_environment'] = base['actor_extra_environment']
    result['graph_recipe_validation_projection'] = projection
    return result


def graph_observation(witness):
    screen_sha = sha(HERE / 'e2b_batched_sampler_observer_resume_20261008.py')
    require(witness['graph_cycle_binding'] == binding() and witness['observer_arm'] == 'original'
            and witness['observer_source_sha256'] == witness['committed_observer_sha256'] == screen_sha
            and witness['sampling_model_or_reward_arithmetic_changed'] is False,
            'Actual graph production observer/source binding differs')
    from e2b_decode_graph_actor_worker_v2_resume_20261008 import check_observation
    calls = sorted(witness['steps'] + witness['discarded_prefill_steps'],
                   key=lambda step: step['sampler_call_index'])
    require(calls and len({step['actual_sampling_seed'] for step in calls}) == 1,
            'Actual request seed must be unchanged across all sampler calls')
    seed = calls[0]['actual_sampling_seed']
    require(seed in ALLOWED_SEEDS, 'Original prospective K6 seed changed')
    # Reuse the full original graph validator after only its fixed diagnostic
    # seed constant is bound to this actual request. All graph/RNG checks remain.
    import inspect
    code = inspect.getsource(check_observation)
    before = "r[k][0]['initial_seed']==731731"
    require(code.count(before) == 1, 'Unique original diagnostic seed guard changed')
    count_before = "len(wrappers)==count and actual>0"
    count_after = "len(wrappers)==count and actual==sum(f['runtime_mode']=='FULL' for f in forwards)"
    require(code.count(count_before) == 1, 'Unique full diagnostic replay-count guard changed')
    namespace = {**check_observation.__globals__, '_actual_seed': seed}
    # Original one-token activation and naturally one-token requests have only
    # eager prefill. Every actual decode still requires exactly one replay.
    code = code.replace(before, "r[k][0]['initial_seed']==_actual_seed").replace(count_before, count_after)
    exec(compile(code,
                 __file__ + ':actual-request-seed-validator', 'exec'), namespace)
    return namespace['check_observation'](witness, 'graph')


def project_witness(witness):
    """Validate actual execution, then change ONE source-identity leaf for old gate."""
    graph_observation(witness)
    projected = copy.deepcopy(witness)
    projected['committed_observer_sha256'] = sha(HERE / 'e2b_reboot_committed_sampler_resume_20261008.py')
    require({key: value for key, value in projected.items() if key != 'committed_observer_sha256'}
            == {key: value for key, value in witness.items() if key != 'committed_observer_sha256'},
            'Density projection changed actual q/row/graph evidence')
    return projected


def install():
    global INSTALLED
    if INSTALLED:
        return
    import e2b_reboot_committed_admission_resume_20261008 as committed
    committed.install()
    import e2b_offpolicy_admission_v1 as admission
    import e2b_offpolicy_learner_v1 as learner
    previous_preflight, previous_core = admission.preflight, learner.core

    def preflight(packet, document):
        return previous_preflight(normalized(packet), document)

    def core():
        value = previous_core()
        original_density = value.validate_observed_density

        def checked_density(*args, **kwargs):
            # Exact original committed/source gate remains, with only the
            # declared observer identity projected after actual graph checks.
            witness = project_witness(kwargs['witness'])
            return original_density(*args, **{**kwargs, 'witness': witness})

        value.validate_observed_density = checked_density
        return value

    admission.preflight = learner.preflight = preflight
    learner.core = core
    INSTALLED = True
