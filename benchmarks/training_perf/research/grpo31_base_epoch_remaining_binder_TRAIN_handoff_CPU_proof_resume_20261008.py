"""Tiny synthetic original CURRENT/math proof for explicit TRAIN stable epochs."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import grpo31_base_epoch_remaining_binder_TRAIN_handoff_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_TRAIN_stable_epoch_CPU_proof_resume_20261008 as fixtures

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3)); checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append({'name': name, 'PASS': True})
    def reject(name, function):
        try: function()
        except (ValueError, TypeError, KeyError): check(name, True)
        else: raise AssertionError('Expected rejection: ' + name)
    original = worker.original; stable = worker.stable; namespace = worker.prepared()
    source_namespace = stable.source_namespace()
    fixtures.fixtures.GROUP = SimpleNamespace(**source_namespace)
    fixtures.fixtures.EXPORT = SimpleNamespace(digest=source_namespace['digest'])
    prespec = original.read(stable.PRESPEC)
    links = [{'path': str(HERE / ('synthetic-TRAIN-export' + str(index) + '.json')), 'sha256': 'a' * 64,
        'source_admission': {'path': str(HERE / ('synthetic-TRAIN-authority' + str(index) + '.json')), 'sha256': 'b' * 64}} for index in range(6)]
    spec = {'maximum_completed_attempts': 6, 'instance_id': prespec['instance_id'],
        'policy': {key: prespec['policy'][key] for key in ('version', 'alias', 'checkpoint')},
        'base_checkpoint_sha256': prespec['policy']['base_checkpoint_sha256'],
        'original_records_source': {'path': str(original.RECORDS), 'sha256': original.sha(original.RECORDS)},
        'earned_export_prefix': links[:2]}
    group_link = {'path': str(HERE / 'synthetic-TRAIN-group.json'), 'sha256': 'c' * 64}
    root_link = {'path': str(HERE / 'synthetic-TRAIN-group-authority.json'), 'sha256': 'd' * 64}
    preparation = {'complete_group_binding': group_link, 'group_source_admission': root_link,
        'source_model_sha256': spec['base_checkpoint_sha256'], 'output_sha256': 'e' * 64,
        'all_six_original_attempts_still_denominator': True, 'bound_source_graph_verified_once': True}
    for layout, rewards in (([0] * 6, [1] * 6), ([0] * 6, [0, 1, 0, 1, 0, 1]), ([0] * 3 + [3] * 3, [0, 1, 0, 1, 0, 1])):
        exports = fixtures.exports(layout, rewards)
        for index, export in enumerate(exports):
            for call in export['calls']:
                for key in ('http', 'capacity'): call[key] = {'path': str(HERE / ('synthetic-TRAIN-' + key + str(index) + '.json')), 'sha256': 'f' * 64}
        group = stable.assemble(exports, spec); group['export_bindings'] = links
        records, result = namespace['payloads'](spec, group)
        check('original six records/rewards/intervals ' + str(layout), records == group['records']
            and result['rewards'] == rewards and result['actions'] == 12 and result['nonempty_compaction_intervals'] == 6)
        check('original zero/mixed population branch ' + str(rewards), result['genuine_nonzero_reward_variance'] is (len(set(rewards)) > 1)
            and result['optimizer_steps'] == 0 and (result['advantages'] == [0.] * 6 if len(set(rewards)) == 1 else abs(sum(result['advantages'])) < 1e-12))
        proof = namespace['native_proof'](group, group_link, root_link, 'e' * 64)
        values, gate = namespace['verify_native_reuse'](proof, preparation, group, 'e' * 64)
        check('actual-shaped new CURRENT kind/mapping/all actions ' + str(layout), proof['kind'] == worker.NATIVE_KIND
            and proof['actual_policy_epochs'] == group['actual_policy_epochs'] and len(values) == 6 and gate['actions'] == 12)
        check('no inherited backward/SUMMARY/whole-policy qualification ' + str(layout), all(proof[key] is False for key in
            ('summary_density_qualified', 'independent_full_policy_forward_qualified', 'native_exact_backward_qualified')))
    for name, mutate in (
        ('fabricated epoch count', lambda g: g.update(actual_epoch_count=6)),
        ('wrong attempt epoch map', lambda g: g['per_attempt_actual_epoch'][0].update(actual_epoch_index=1)),
        ('wrong declared epoch attempt coverage', lambda g: g['actual_policy_epochs'][0]['attempt_indices'].pop()),
        ('wrong task selected', lambda g: g.update(instance_id='fastapi_14301')),
        ('unearned distinct-owner old schema', lambda g: g.update(schema='grpo31_BASE_per_attempt_epoch_group_v1')),
        ('threshold relaxation', lambda g: g['per_case_CURRENT'][0]['original_verification']['strict_current_native_vs_behavior'].update(thresholds_unchanged={'mean_abs': 1., 'max_abs': 1.})),
    ):
        bad = copy.deepcopy(group); mutate(bad); reject(name, lambda: namespace['payloads'](spec, bad))
    for name in ('payloads', 'verify_native_reuse', 'original_functions'):
        check('original ' + name + ' code unchanged', namespace[name].__code__ is getattr(original, name).__code__)
    check('original main omitted from source-only API', 'main' not in namespace)
    check('five exact inverse metadata/epoch seams', set(worker.trees()[1].values()) == {1})
    check('no framework imports', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton')))
    result = {'schema': 'grpo31_TRAIN_stable_epoch_original_handoff_CPU_proof_v1', 'status': 'PASS',
        'check_count': len(checks), 'checks': checks, 'scope': 'Synthetic source-only original math/CURRENT reuse; no runnable controller, learner/registry, actual outcomes, runtime or quality admission.',
        'actual_outcomes_read': False, 'GPU_HTTP_framework_Docker_optimizer_calls': 0,
        'worker': {'path': str(Path(worker.__file__).resolve()), 'sha256': original.sha(worker.__file__)},
        'proof_source': {'path': str(Path(__file__).resolve()), 'sha256': original.sha(__file__)},
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    output = HERE / 'grpo31-base-remaining-independent-TRAIN-handoff-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': original.sha(output), 'check_count': len(checks), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
