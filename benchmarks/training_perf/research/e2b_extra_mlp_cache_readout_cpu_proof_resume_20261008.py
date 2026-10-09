"""Cheap CPU-only regression of the newly changed cache/readout contracts."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import e2b_extra_mlp_cache_readout_resume_20261008 as reader


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {40, 41})
    reference = reader.stats.load_job(reader.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_fused_norm_sft_resume_20261008_fused_v3_r6')
    config = json.loads((reader.ROOT / 'models/gemma-4-E2B-it/config.json').read_text())
    old_archive, old_read = reader.joint.archived, reader.stats.read
    reader.joint.archived = lambda *_: (config, 'synthetic-config')
    checks = []
    try:
        for arm in ('native', 'extra2'):
            item = copy.deepcopy(reference); item['path'] = Path('/synthetic')
            plan = {'source_sha256': {reader.ENTRY: 'synthetic-entry'}}
            witnesses = {}
            for rank, report in enumerate(item['result']['per_rank']):
                changed = arm == 'extra2' and rank in (2, 3, 4)
                if changed:
                    for layer in ('15', '17'):
                        report['checkpoint_cache']['projections'][layer] = ['gate_proj', 'up_proj', 'down_proj']
                    for row in report['rows']:
                        observation = row['checkpoint_cache_observation']; tokens = row['input_tokens']
                        observation['saved_calls'] += 4; observation['reused_calls'] += 4
                        observation['saved_output_bytes'] += tokens * 98304
                        observation['avoided_matrix_flops'] += tokens * 150994944
                    report['checkpoint_cache']['counts'] = {key: sum(row['checkpoint_cache_observation'][key] for row in report['rows'])
                        for key in report['checkpoint_cache']['counts']}
                witnesses[str(item['path'] / f'worker/extra-mlp-cache-runtime-rank{rank}.json')] = dict(
                    schema='e2b_extra_mlp_cache_runtime_v1', rank=rank, completed=True, cache_arm=arm, plan_sha256='synthetic-plan',
                    entry_sha256='synthetic-entry', original_SFT_source_forks=0, automatic_promotion=False, configure_calls=1,
                    capacity_bytes=report['checkpoint_cache']['device_capacity_bytes'], added_projection_count=4 if changed else 0,
                    added_layers=[15, 17] if changed else [], original_context_factory_reused=True, original_configure_restored=True)
            reader.stats.read = lambda path: witnesses[str(path)]
            reader.cache_contract(item, arm, plan, 'synthetic-plan'); checks.append(arm + '_sevenpass_source_count_ledger_pass')
            mutations = [lambda x: x['result']['per_rank'][2]['checkpoint_cache']['projections']['15'].append('down_proj'),
                lambda x: x['result']['per_rank'][2]['rows'][1]['checkpoint_cache_observation'].__setitem__('reused_calls', 0),
                lambda x: x['result']['per_rank'][2]['rows'][1]['checkpoint_cache_observation'].__setitem__('saved_output_bytes', 0),
                lambda x: x['result']['per_rank'][2]['rows'][1]['checkpoint_cache_observation'].__setitem__('avoided_matrix_flops', 0),
                lambda x: x['result']['per_rank'][0]['checkpoint_cache'].__setitem__('device_capacity_bytes', 24 * 2**30),
                lambda x: x['result']['per_rank'][3]['checkpoint_cache']['counts'].__setitem__('saved_calls', 0)]
            for index, mutate in enumerate(mutations):
                bad = copy.deepcopy(item); mutate(bad)
                try: reader.cache_contract(bad, arm, plan, 'synthetic-plan')
                except ValueError: checks.append(arm + '_invalid_cache_' + str(index) + '_rejected')
                else: raise AssertionError('Invalid cache admitted')
            path = '/synthetic/worker/extra-mlp-cache-runtime-rank2.json'
            for key, value in (('configure_calls', 2), ('original_configure_restored', False), ('completed', False), ('entry_sha256', 'wrong')):
                original = witnesses[path][key]; witnesses[path][key] = value
                try: reader.cache_contract(item, arm, plan, 'synthetic-plan')
                except ValueError: checks.append(arm + '_invalid_witness_' + key + '_rejected')
                else: raise AssertionError('Invalid witness admitted')
                witnesses[path][key] = original
    finally:
        reader.joint.archived, reader.stats.read = old_archive, old_read
    # The unchanged complete selected stack checks are already regression tested.
    # Compile and invoke their exact extracted tail against retained native metadata.
    selected = reader.stats.load_job(reader.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_paired_mul_sft_resume_20261008_native_v3_r6')
    oldplan = reader.joint.archived(selected, reader.joint.argument(selected['job']['command'], 'plan'))
    expected, rows, layers = reader.joint.verify_training(selected, oldplan[0])
    reader.selected_runtime(selected, oldplan[0], oldplan[1], rows, layers)
    checks.append('inherited_complete_selected_runtime_guards_retained_reference_pass')
    quiet = subprocess.run([sys.executable, str(Path(reader.__file__))], capture_output=True, text=True, check=True)
    assert json.loads(quiet.stdout) == {'dispatch_allowed': False, 'GPU_calls': 0}
    checks.append('default_off_no_dispatch')
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    out = reader.HERE / 'e2b-extra-mlp-cache-readout-resume-20261008-CPU-proof-v1.json'
    value = dict(checks=checks, passed=len(checks), CPU_seconds=time.monotonic()-began, GPU_calls=0,
        new_candidate_outcomes_read=False, reader_sha256=hashlib.sha256(Path(reader.__file__).read_bytes()).hexdigest(),
        scope='New cache counts/bytes/work/capacity/install witnesses tested with retained control metadata and independently added four-product deltas; unchanged selected runtime guards reused. No new GPU/fullstate results read.')
    with out.open('x') as stream: json.dump(value, stream, indent=2); stream.write('\n')
    print(json.dumps(value))


if __name__ == '__main__': main()
