"""Prospective FP32-attention cycle with the original V3 lifecycle and energy.

Only the arithmetic/collector bindings and runtime admission change. Import and
preflight perform no GPU, HTTP, Docker or model actions.
"""
import hashlib
from pathlib import Path
import re
from types import SimpleNamespace

SOURCE = Path(__file__).with_name('e2b_full_cycle_parent_v3.py')
SOURCE_SHA = 'b4db74fa8cad8342f3b8dbcfb6d97c2fbde45ad4de9c9d0f4e01428825db9822'


def admission(packet, original):
    require, sha = original['require'], original['sha']
    learner = original['learner']
    report = learner.preflight(packet, {
        'actor_identity': packet['identity'], 'cycle_id': packet['cycle_id'], 'rollouts': []})
    density = original['pinned'](packet['density_packet'])
    tested = density['original_packet']
    original['owner'].packet_gate(tested)
    require(density['arithmetic_mode'] == report['arithmetic_mode'] == packet['identity']['arithmetic_mode']
            and density['density_thresholds_unchanged'] == {
                'mean_abs_logprob_error': .02, 'max_abs_logprob_error': .10},
            'Qualified FP32-attention arithmetic or density limits changed')
    require(packet['gpus'] == [0, 2] and packet['server_cores'] == list(range(8))
            and packet['learner_cores'] == list(range(8, 12)) and packet['collector_cores'] == [12, 13]
            and packet['task_id'] == 'fastapi_14301' and packet['episode_timeout_seconds'] == 120
            and packet['update_timeout_seconds'] == packet['restore_timeout_seconds'] == 120
            and packet['parent_timeout_seconds'] == 1200,
            'Prepared GPU/CPU/task/phase bounds changed')
    require(len(packet['seeds']) == 6 and len(set(packet['seeds'])) == 6
            and all(type(seed) is int for seed in packet['seeds'])
            and re.fullmatch(r'[A-Za-z0-9_-]+', packet['cycle_id']), 'Fresh K6 seeds/cycle required')
    adapter = packet['initial_adapter']
    require(Path(adapter['path']) == Path(adapter['directory'])/'adapter_model.safetensors'
            and sha(adapter['path']) == packet['identity']['adapter_sha256'] == report['adapter_sha256']
            == tested['adapter']['export']['safetensors_file_sha256']
            and packet['identity']['actor_alias'] == tested['adapter']['alias'],
            'Qualified initial acting adapter bytes or alias differ')
    overrides = list(tested['actor_overrides'])
    overrides[overrides.index('--worker-extension-cls') + 1] = 'e2b_cycle_runtime_witness_v1.CycleWitness'
    require(packet['actor'] == tested['actor'] and packet['actor_overrides'] == overrides
            and packet['actor_extra_environment'] == tested['actor_extra_environment'],
            'Qualified actor recipe/environment/observer changed')
    expected_argv = [str(original['PYTHON']), str(original['ENTRY']), *packet['actor']['argv'][1:],
                     *overrides, '--lora-modules', packet['identity']['actor_alias']+'='+adapter['directory']]
    require(report['actor_recipe']['argv'] == expected_argv
            and report['actor_recipe']['math_overrides'] == overrides,
            'Actual tested actor invocation differs from the prospective parent')
    sources = packet['source_sha256']
    require(all(sources.get(path) == digest for path, digest in report['runtime_source_sha256'].items()),
            'Qualified runtime sources absent from the cycle packet')
    original['head_gate'](report['realized_FP32_head'], sources)
    here = Path(__file__).parent
    mandatory = (Path(__file__), SOURCE, original['ENTRY'], original['COLLECTOR'], original['LEARNER'],
                 learner.CORE, here/'e2b_public_episode_worker_v1.py', here/'e2b_public_episode_v1.py',
                 here/'e2b_actor_density_v1.py', here/'e2b_chat_capture_v1.py',
                 here/'e2b_chat_sampler_witness_v1.py', here/'e2b_cycle_runtime_witness_v1.py',
                 here/'e2b_owner_snapshot_v1.py', here/'e2b_owner_snapshot_v2.py', original['ENERGY'])
    require(all(sources.get(str(path)) == sha(path) for path in mandatory),
            'Parent/lifecycle/callback/observer fingerprints incomplete')
    return density


def lifecycle_source():
    code = SOURCE.read_text()
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Original parent lifecycle/energy source changed')
    replacements = (('e2b_full_cycle_learner_v1', 'e2b_full_cycle_learner_v3', 2),
                    ('e2b_public_episode_worker_v1', 'e2b_public_episode_worker_v2', 3),
                    ('import e2b_owner_snapshot_v1 as owner_evidence',
                     'import e2b_owner_snapshot_v2 as owner_evidence', 1),
                    ('owner_evidence.check_owners(os.getpid(), (0, 2), self.baseline, self.output)',
                     'owner_evidence.check_owners(os.getpid(), (0, 2), self.baseline, self.output, '
                     "graphics_exception=self.packet['graphics_session'])", 1),
                    ("'e2b_full_cycle_parent_v3'", "'e2b_full_cycle_parent_v4'", 1))
    for before, after, count in replacements:
        if code.count(before) != count:
            raise ValueError('Original binding seam changed: '+before)
        code = code.replace(before, after)
    return code


def prepared():
    namespace = {'__name__': '_e2b_parent_v4_lifecycle', '__file__': str(Path(__file__).resolve())}
    exec(compile(lifecycle_source(), str(SOURCE)+':FP32-bindings', 'exec'), namespace)
    namespace['admission'] = lambda packet: admission(packet, namespace)
    return SimpleNamespace(**namespace)


if __name__ == '__main__':
    prepared().main()
