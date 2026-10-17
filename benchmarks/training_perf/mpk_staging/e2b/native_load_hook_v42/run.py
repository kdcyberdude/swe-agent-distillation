"""Two bounded native controls; stop if the first cannot reproduce native335."""
import argparse
import json
from pathlib import Path
import base

LABEL = 'adk-e2b-native-load-hook-20261017-v42'


def validate_phase(spec):
    directory=Path(spec['output'])/'generation'
    completion=json.loads((directory/'completion.json').read_text())
    if not completion['completed'] or completion['model_responses']!=9:raise ValueError('Original nine native responses required')
    data=json.loads(Path(spec['input']).read_text())
    rows=[json.loads(line) for line in (directory/'outputs.jsonl').read_text().splitlines()]
    if len(rows)!=9 or [r['call'] for r in rows]!=[1]*6+[2,3,4]:raise ValueError('Original native history required')
    for row,request in zip(rows,data['requests']+data['requests'][:3],strict=True):
        if row['index']!=request['index'] or row['actual_prompt_token_ids']!=request['prompt_token_ids'] or not 1<=len(row['token_ids'])<=512 or row['metrics']['is_corrupted'] or row['metrics']['num_preemptions']:
            raise ValueError('Original request work differs')
    expected=dict(data['config'],worker_extension_cls='inference_e2b_native_state.E2BNativeStateProbe')
    expected['worker_cls']='native_worker.PassthroughWorker'
    if completion['config']!=expected:raise ValueError('Only the explicit worker class may differ')
    from gates import compare_native_target
    compare_native_target(rows[-1],json.loads(Path(spec['reference']).read_text()))
    return dict(phase=spec['phase'],native335_exact=True,responses=9,Mirage_executed=False)


def validate_pair(first, second):
    if first['phase'] != 'forward' or second['phase'] != 'codecache':
        raise ValueError('Native forwarding must precede the post-load codecache import')
    if first['label'] != LABEL or first['label'] != second['label']:
        raise ValueError('Only the original paired load-hook attempt')
    a, b = Path(first['output']), Path(second['output'])
    if a.name != 'forward' or b.name != 'codecache' or a.parent != b.parent:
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
    if Path(spec['output']).parent != base.ART / 'e2b_native_load_hook_v42':
        raise ValueError('Original V42 output root required')
    return spec


def outer(spec, path, expected):
    second_path = Path(spec['paired_spec']); second_sha = spec['paired_spec_sha256']
    second = base.read_spec(second_path, second_sha)
    validate_pair(spec, second)
    output = Path(spec['output']).parent
    if output.exists(): raise ValueError('New immutable paired native attempt required')
    phases = []
    current = 'forward'
    try:
        for current_spec, current_path, current_sha in ((spec, path, expected), (second, second_path, second_sha)):
            current = current_spec['phase']
            base.outer(current_spec, current_path, current_sha)
            completion = validate_phase(current_spec)
            if not completion['native335_exact'] or completion['responses'] != 9 or completion['phase'] != current or completion['Mirage_executed']:
                raise ValueError('Completed original335 phase required before continuing')
            phases.append(current)
            base.write(output / 'progress.json', dict(completed_phases=phases, next_phase='codecache' if current == 'forward' else None))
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
    if args.mode == 'worker':
        spec=base.read_spec(args.spec,args.spec_sha256)
        import os
        if spec['phase'] not in ('forward','codecache') or (os.environ.get('E2B_NATIVE_CLASS_MODE')!='passthrough' or os.environ.get('E2B_LOAD_MODE')!=spec['phase']):
            raise ValueError('Only the admitted native load-hook phase')
        for path,expected in spec['image_sources'].items():
            if base.sha(path)!=expected:raise ValueError('Pinned image source changed')
        import state_controller
        state_controller.worker(argparse.Namespace(output=Path('/out/generation')),json.loads(Path(spec['input']).read_text()))
    else:
        spec = read_spec(args.spec, args.spec_sha256)
        print(json.dumps(dict(passed=True, source_pins=len(spec['source_sha256']), GPU_calls=0)))
