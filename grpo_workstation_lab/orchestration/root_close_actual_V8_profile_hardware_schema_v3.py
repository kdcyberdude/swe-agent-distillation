"""Retain profile gates; source missing hardware metadata from an actual UUID-bound receipt."""
import argparse
import importlib
from pathlib import Path
import sys
from types import FunctionType

LAB = Path(__file__).resolve().parents[1]
CAPABILITY = LAB / 'experiments/PERSISTENTMLPVJPSAMECTACOMPONENT5090V1/rank_0_started.json'
CAPABILITY_SHA = '8f92fe9a410d67be172d6f578364b7fd6f0515d69b538b005ed4110e3d504427'
BOOT = '37c9f5d9-3899-4988-9d60-6212b10a184a'


def namespace(source):
    scope = {**source.__dict__, '__file__': __file__, 'EXPECTED_OWNER': None}
    original_bound = source.bound

    def bound(row, started, manifest, owner, manifest_sha):
        source.require(source.owned.sha(CAPABILITY) == CAPABILITY_SHA
            and Path('/proc/sys/kernel/random/boot_id').read_text().strip() == BOOT,
            'Exact actual hardware receipt and unchanged boot required')
        hardware = source.load(CAPABILITY)
        source.require(hardware['uuid'] == row['uuid'] == source.GPU5_UUID
            and hardware['actual_compute_capability'] == [12, 0], 'Exact physical GPU5 hardware required')
        if 'actual_compute_capability' in row:
            source.require(row['actual_compute_capability'] == hardware['actual_compute_capability'], 'Conflicting hardware metadata')
        # A read-only schema view; the original profile receipt remains untouched.
        original_bound({**row, 'actual_compute_capability': hardware['actual_compute_capability']},
            started, manifest, owner, manifest_sha)

    scope['bound'] = bound
    for name in ('immutable_inputs', 'classify', 'completed_links', 'profile_links', 'main'):
        function = getattr(source, name)
        scope[name] = FunctionType(function.__code__, scope, function.__name__, function.__defaults__, function.__closure__)
    function = source.close
    scope['close'] = FunctionType(function.__code__, {**function.__globals__, **scope},
        function.__name__, function.__defaults__, function.__closure__)
    return scope


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--scope', choices=('global', 'local'), required=True)
    args, remaining = parser.parse_known_args()
    source = importlib.import_module('root_close_actual_V8_' + args.scope + '8767_profile_v2')
    scope = namespace(source)
    sys.argv = [sys.argv[0], *remaining]
    scope['main']()
    if '--execute' in remaining:
        source.owned.create(source.LAB / 'experiments' / source.IDENT / 'root_hardware_schema_provenance_v3.json', {
            'kind': 'ROOT_original_profile_missing_capability_schema_provenance_v3',
            'hardware_fact_source': source.link(CAPABILITY), 'unchanged_boot': BOOT,
            'profile_worker_did_not_publish_capability': True, 'raw_receipts_changed': False,
            'hardware_fact_is_separate_UUID_bound_observation': True,
            'original_byte_owner_terminal_lease_gates_unchanged': True,
            'helper_sha256': source.owned.sha(Path(__file__))})
