"""Two bounded native controls; stop if the first cannot reproduce native335."""
import argparse
import json
from pathlib import Path
import base

LABEL = 'adk-e2b-native-allocation-20261017-v39'


def validate_pair(first, second):
    if first['phase'] != 'none' or second['phase'] != 'allocation_only':
        raise ValueError('No-observer control must precede allocation-only control')
    if first['label'] != LABEL or first['label'] != second['label']:
        raise ValueError('Only the original paired allocation attempt')
    a, b = Path(first['output']), Path(second['output'])
    if a.name != 'none' or b.name != 'allocation_only' or a.parent != b.parent:
        raise ValueError('Separate sibling phase outputs required')
    differences = {'phase', 'output', 'paired_spec', 'paired_spec_sha256', 'source_sha256'}
    if {k:v for k,v in first.items() if k not in differences} != {k:v for k,v in second.items() if k not in differences}:
        raise ValueError('Both controls must preserve the same original configuration and sources')
    if first['source_sha256'][first['paired_spec']] != first['paired_spec_sha256']:
        raise ValueError('Paired phase spec must be pinned')
    if {k:v for k,v in first['source_sha256'].items() if k != first['paired_spec']} != second['source_sha256']:
        raise ValueError('Both controls must pin identical source/input bytes')


def read_spec(path, expected):
    spec = base.read_spec(path, expected)
    second = base.read_spec(Path(spec['paired_spec']), spec['paired_spec_sha256'])
    validate_pair(spec, second)
    if Path(spec['output']).parent != base.ART / 'e2b_native_allocation_v39':
        raise ValueError('Original V39 output root required')
    return spec


def outer(spec, path, expected):
    second_path = Path(spec['paired_spec']); second_sha = spec['paired_spec_sha256']
    second = base.read_spec(second_path, second_sha)
    validate_pair(spec, second)
    output = Path(spec['output']).parent
    if output.exists(): raise ValueError('New immutable paired native attempt required')
    phases = []
    current = 'none'
    try:
        for current_spec, current_path, current_sha in ((spec, path, expected), (second, second_path, second_sha)):
            current = current_spec['phase']
            base.outer(current_spec, current_path, current_sha)
            completion = json.loads((Path(current_spec['output']) / 'generation/completion.json').read_text())
            if not completion['native335_exact'] or completion['responses'] != 9 or completion['phase'] != current or completion['Mirage_executed']:
                raise ValueError('Completed original335 phase required before continuing')
            phases.append(current)
            base.write(output / 'progress.json', dict(completed_phases=phases, next_phase='allocation_only' if current == 'none' else None))
        base.write(output / 'completion.json', dict(completed=True, native335_exact_in_both=True,
            phases=phases, responses=18, Mirage_executed=False, full_quality=False, speed_qualified=False,
            GPU_successors_admitted=0))
    except BaseException as error:
        if output.exists():
            base.write(output / 'failure.json', dict(phase=current, completed_phases=phases,
                error_type=type(error).__name__, error=str(error), Mirage_executed=False, GPU_successors_admitted=0))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=('worker', 'check'))
    parser.add_argument('--spec', type=Path, required=True); parser.add_argument('--spec-sha256', required=True)
    args = parser.parse_args()
    if args.mode == 'worker': base.worker(base.read_spec(args.spec, args.spec_sha256))
    else:
        spec = read_spec(args.spec, args.spec_sha256)
        print(json.dumps(dict(passed=True, source_pins=len(spec['source_sha256']), GPU_calls=0)))
