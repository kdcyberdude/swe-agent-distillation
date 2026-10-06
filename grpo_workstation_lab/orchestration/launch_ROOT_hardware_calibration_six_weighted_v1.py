"""ROOT-only weighted calibration; reuse exact ownership and closure protocol."""
import hashlib
from types import FunctionType
import launch_ROOT_hardware_calibration_six_v4 as __source

if hashlib.sha256(__source.Path(__source.__file__).read_bytes()).hexdigest() != '0db3f07be342f92458bedab8258af1a7097e5f0151e22c1faf8ddfe575631a00':
    raise ValueError('Exact closed hardware parent required')
globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
for _name, _value in vars(__source).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__source):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
O = G / 'experiments/HARDWARECAL6WEIGHTEDV1'
LEAF = G / 'adapters/hardware_roofline_microbench_six_weighted_v1.py'
READY = G / 'reports/hardware_roofline_microbench_six_weighted_v1_CPU_preparation.json'
READY_SHA = None
_build = build


def build():
    global READY_SHA
    READY_SHA = p.sha(READY)
    manifest, entry = _build()
    manifest.update(kind='ROOT_fixed_six_weighted_hardware_calibration_v1', unit='grpo-lab-hardwarecal6weightedv1.service',
        changed_assignment_and_work_quantity=True, matched_cycle_speed_claim=False)
    manifest['resource_request'].update(ports=[29846], cpu_threads=24,
        host_ram_peak_gib_estimate=48, host_ram_reserve_gib=16, timeout_seconds=900)
    return manifest, entry


execute = FunctionType(execute.__code__.replace(co_consts=tuple(
    'hardware_roofline_microbench_six_weighted_complete_v1' if x == 'hardware_roofline_microbench_six_complete_v3' else x
    for x in execute.__code__.co_consts)), globals(), execute.__name__, execute.__defaults__, execute.__closure__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--preparation-sha')
    args = parser.parse_args()
    if args.execute:
        c.require(args.preparation_sha is not None and p.sha(READY) == args.preparation_sha,
            'ROOT must supply the exact sealed weighted preparation SHA before admission')
    manifest, entry = build()
    if args.execute: execute(manifest, entry)
    else: print(json.dumps({'status': 'CPU_dry_only', 'manifest': manifest, 'allowed_owner_cmdlines': [entry]}))

if __name__ == '__main__': main()
