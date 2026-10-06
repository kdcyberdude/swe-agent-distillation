"""ROOT-only natural closure; default prepares source without live queries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import FunctionType

import root_close_actual_BASE_shared_host_MLP_cycle_v1 as original

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/RESUMBASESHAREDMLPSTREAM1'
INPUTS = LAB / 'reports/ROOT_actual_BASE_shared_host_MLP_stream_closed_inputs_v1.json'
TERMINAL = 'root_actual_natural_terminal_after_full_stream_cycle_v1.json'
ARM = 'shared_host_dense_prepared_lazy_MLP_four_stable_streams'
ORIGINAL_SHA = '8744585cdbd12a0078a553330017eab1274d1370d2fd1a2b02c0d6998e6f03c1'
OWNER = (891405, 10076452, '5ef385dadcd9430887fa4b5162d20dfc')
INITIAL_PINS = {'manifest.json': '615adb3f7bce29ecb33549a9912e5473c2f2975a0a3adb5c1e4d3da66d8aa09b',
    'parent_owned_v1.json': 'cfc4139b369c6f027c99b7d630aa1f947b535dedfbbe812ad30021a6eec2d2e5'}
FIXED_NAMES = ('manifest.json', 'parent_owned_v1.json', 'parent_admission_v1.json',
    'historical_baseline_access_v1.json', 'candidate_cycle_result.json',
    'candidate_cycle_completion_untimed.json', TERMINAL, 'root_actual_exact_lease_closed_v1.json')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepared_tree():
    if sha(original.__file__) != ORIGINAL_SHA:
        raise RuntimeError('Exact working MLP closure wrapper required')
    replacements = {**original.REPLACEMENTS,
        'experiments/RESUMBASESHARED1': 'experiments/' + OUT.name,
        474935: OWNER[0], 5898448: OWNER[1], 'a334c8a8bcc541b8bd5eb4697f9473e4': OWNER[2],
        'shared_host_dense_prepared': ARM,
        'root_actual_natural_terminal_before_p3_serving_v1.json': TERMINAL,
        'ROOT_actual_BASE_shared_host_cycle_natural_terminal_v1':
            'ROOT_actual_BASE_shared_host_MLP_stream_cycle_natural_terminal_v1',
        'state.BASE_shared_host_close_v1.tmp': 'state.BASE_shared_host_MLP_stream_close_v1.tmp',
        'ROOT_actual_BASE_shared_host_exact_lease_closed_v1':
            'ROOT_actual_BASE_shared_host_MLP_stream_exact_lease_closed_v1',
        'actual_shared_host_owner_naturally_closed': 'actual_shared_host_MLP_stream_owner_naturally_closed'}
    return FunctionType(original.prepared_tree.__code__,
        {**original.prepared_tree.__globals__, 'REPLACEMENTS': replacements})()


def execute():
    if any(sha(OUT / name) != digest for name, digest in INITIAL_PINS.items()):
        raise RuntimeError('Actual launch identities changed')
    manifest = json.loads((OUT / 'manifest.json').read_text())
    owner = json.loads((OUT / 'parent_owned_v1.json').read_text())
    if manifest['id'] != OUT.name or manifest['coordinator_command'] != owner['cmdline']:
        raise RuntimeError('Exact launched full-stream owner/namespace required')
    epoch = tuple(owner[key] for key in ('main_pid', 'main_start_ticks', 'invocation_id'))
    if epoch != OWNER:
        raise RuntimeError('Exact actual owner epoch required')
    namespace = {'__file__': __file__, '__name__': 'ROOT_exact_stream_closure_core'}
    exec(compile(prepared_tree(), __file__, 'exec'), namespace)
    namespace['main']()
    terminal = json.loads((OUT / TERMINAL).read_text())
    success = terminal['actual_systemd_outcome'] == {'Result': 'success', 'ExecMainStatus': '0'}
    names = FIXED_NAMES if success else ('manifest.json', 'parent_owned_v1.json', TERMINAL,
        'root_actual_exact_lease_closed_v1.json', 'candidate_cycle_failure.json', 'candidate_failed_children_closed_v1.json')
    row = {'kind': 'ROOT_actual_BASE_shared_host_MLP_stream_closed_inputs_v1', 'id': OUT.name,
        'actual_service_success': success, 'original_owner': owner,
        'fixed': {name: sha(OUT / name) for name in names},
        'closure_helper': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        'qualification_claimed': False, 'campaign_counter_mutations': 0}
    with INPUTS.open('x') as handle:
        json.dump(row, handle, indent=2, sort_keys=True); handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    directory = os.open(INPUTS.parent, os.O_RDONLY)
    try: os.fsync(directory)
    finally: os.close(directory)
    return {'closed_inputs': {'path': str(INPUTS), 'sha256': sha(INPUTS)},
        'actual_service_success': success, 'qualification_claimed': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.execute:
        row = execute()
    else:
        compile(prepared_tree(), __file__, 'exec')
        row = {'status': 'CPU_source_ready_exact_actual_owner_bound', 'id': OUT.name, 'expected_owner': list(OWNER),
            'runtime_actions': 0, 'qualification_claimed': False, 'closed_inputs': str(INPUTS)}
    print(json.dumps(row)); return row


if __name__ == '__main__': main()
