"""Tiny prospective cache-route/ledger proof; no new model or pair outputs."""
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from unittest.mock import patch

import e2b_single_mlp_cache_readout_resume_20261008 as reader


def main():
    began = time.monotonic(); checks = []
    config = {'text_config': {'hidden_size': 1536, 'layer_types': ['source-bound'] * 35}}
    old = (reader.HERE / 'e2b_extra_mlp_cache_readout_resume_20261008.py').read_text()
    expected = old.replace('e2b_extra_mlp_cache', 'e2b_single_mlp_cache').replace(
        'e2b-extra-mlp-cache', 'e2b-single-mlp-cache').replace('extra-mlp-cache-runtime', 'single-mlp-cache-runtime').replace(
        'extra2', 'extra1').replace('two extra SAC caches', 'one extra SAC cache pair').replace(
        'i in (15, 17)', 'i in (15,)').replace('four-pointer', 'two-pointer').replace(
        '4 if changed else 0', '2 if changed else 0').replace('[15, 17] if changed else []', '[15] if changed else []').replace(
        '{40, 41}', '{36, 37}')
    assert expected == Path(reader.__file__).read_text()
    checks.append('original full42trajectory/full100adapter/allrank400Adam/update1grad/resource/admission/energy guards bytes unchanged after declared route and identity substitutions')
    for arm in ('native', 'extra1'):
        reports, witnesses = [], {}
        for rank in range(6):
            wide_capacity = rank in (0, 1, 5)
            changed = arm == 'extra1' and not wide_capacity
            selected = {str(i): ['gate_proj', 'up_proj', 'down_proj'] if wide_capacity or i < 15 or i % 2 == 0
                or changed and i == 15 else ['down_proj'] for i in range(35)}
            rows = []
            for tokens in (2, 2, 3, 4, 5, 6, 7):
                calls, saved_bytes, work = 0, 0, 0
                for index, names in selected.items():
                    width = 6144 if int(index) < 15 else 12288
                    for name in names:
                        calls += 1
                        saved_bytes += tokens * 2 * (1536 if name == 'down_proj' else width)
                        work += tokens * 2 * 1536 * width
                rows.append({'input_tokens': tokens, 'checkpoint_cache_observation': {
                    'saved_calls': calls, 'reused_calls': calls, 'saved_output_bytes': saved_bytes,
                    'avoided_matrix_flops': work}})
            assert calls == (105 if wide_capacity else 87 if changed else 85)
            metadata = {'mode': 'mlp_window_capacity', 'layer_indices': list(range(35)), 'projections': selected,
                'device_capacity_bytes': (32 if wide_capacity else 24) * 2**30,
                'counts': {name: sum(row['checkpoint_cache_observation'][name] for row in rows)
                           for name in rows[0]['checkpoint_cache_observation']}}
            reports.append({'checkpoint_cache': metadata, 'rows': rows})
            witnesses[f'/synthetic/worker/single-mlp-cache-runtime-rank{rank}.json'] = dict(
                schema='e2b_single_mlp_cache_runtime_v1', rank=rank, completed=True, cache_arm=arm,
                plan_sha256='synthetic-plan', entry_sha256='synthetic-entry', original_SFT_source_forks=0,
                automatic_promotion=False, configure_calls=1, capacity_bytes=metadata['device_capacity_bytes'],
                added_projection_count=2 if changed else 0, added_layers=[15] if changed else [],
                original_context_factory_reused=True, original_configure_restored=True)
        item = {'path': Path('/synthetic'), 'result': {'per_rank': reports}}
        plan = {'source_sha256': {reader.ENTRY: 'synthetic-entry'}}
        with patch.object(reader.joint, 'archived', return_value=(config, 'synthetic-config')), \
             patch.object(reader.stats, 'read', side_effect=lambda path: witnesses[str(path)]):
            reader.cache_contract(item, arm, plan, 'synthetic-plan')
            checks.append(arm + '_exact_sevenpass_85_87_105_route_and_independent_two_product_byte_work_ledger')
            for label, mutate in [
                ('undeclared_layer17', lambda value: value['result']['per_rank'][2]['checkpoint_cache']['projections']['17'].append('gate_proj')),
                ('missing_replay', lambda value: value['result']['per_rank'][2]['rows'][1]['checkpoint_cache_observation'].update(reused_calls=0)),
                ('wrong_saved_bytes', lambda value: value['result']['per_rank'][2]['rows'][1]['checkpoint_cache_observation'].update(saved_output_bytes=0)),
                ('wrong_avoided_work', lambda value: value['result']['per_rank'][2]['rows'][1]['checkpoint_cache_observation'].update(avoided_matrix_flops=0)),
                ('changed_5090_route', lambda value: value['result']['per_rank'][0]['checkpoint_cache'].update(device_capacity_bytes=24 * 2**30)),
                ('wrong_total', lambda value: value['result']['per_rank'][3]['checkpoint_cache']['counts'].update(saved_calls=0))]:
                bad = copy.deepcopy(item); mutate(bad)
                try: reader.cache_contract(bad, arm, plan, 'synthetic-plan')
                except ValueError: checks.append(arm + '_' + label + '_rejects')
                else: raise AssertionError('Invalid cache admitted: ' + label)
            witness = witnesses['/synthetic/worker/single-mlp-cache-runtime-rank2.json']
            for key, value in [('added_projection_count', 4), ('added_layers', [15, 17]),
                               ('original_configure_restored', False), ('completed', False)]:
                original = witness[key]; witness[key] = value
                try: reader.cache_contract(item, arm, plan, 'synthetic-plan')
                except ValueError: checks.append(arm + '_witness_' + key + '_rejects')
                else: raise AssertionError('Invalid witness admitted: ' + key)
                finally: witness[key] = original
    quiet = subprocess.run([sys.executable, reader.__file__], capture_output=True, text=True, check=True, timeout=5)
    assert json.loads(quiet.stdout) == {'dispatch_allowed': False, 'GPU_calls': 0}
    checks.append('defaultoff_source_only_no_actual_pair_or_framework_reads')
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    output = reader.HERE / 'e2b-single-mlp-cache-readout-resume-20261008-CPU-proof-v2.json'
    report = {'schema': 'e2b_single_mlp_cache_readout_CPU_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'reader_sha256': reader.stats.sha(Path(reader.__file__)),
        'proof_source_sha256': reader.stats.sha(Path(__file__)), 'CPU_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'GPU_calls': 0, 'framework_imports': 0,
        'new_candidate_outcomes_read': False,
        'scope': 'New 85->87 two-pointer layer15 route/bytes/FLOPs/witness ledger on tiny independent synthetic rows. Original admission/fulltrajectory/state/selected runtime/energy guards retained by exact source transform; existing successful tests not repeated. Actual GPU memory fit and complete-state/performance pair remain unassessed.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'seconds': report['CPU_seconds'],
                      'sha256': reader.stats.sha(output)}))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    main()
