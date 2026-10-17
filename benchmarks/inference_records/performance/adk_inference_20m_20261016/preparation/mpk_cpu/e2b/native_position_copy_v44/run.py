"""Bounded native capture using the state-controller request flow."""
import argparse
import json
from pathlib import Path
import base

LABEL = 'adk-e2b-native-position-copy-20261017-v44'
OUTPUT = base.ART / 'e2b_native_position_copy_v44'


def read_spec(path, expected):
    spec = base.read_spec(path, expected)
    if spec['label'] != LABEL or Path(spec['output']) != OUTPUT:
        raise ValueError('Only the frozen V44 capture attempt')
    data=json.loads(Path(spec['input']).read_text());reference=json.loads(Path(spec['reference']).read_text())
    if len(data['requests'][2]['prompt_token_ids'])!=112 or len(reference['token_ids'])!=335 or spec['observation_positions']!=[112,445]:
        raise ValueError('Original useful decode positions112 through445 required')
    return spec


def validate_generation(spec):
    directory = Path(spec['output']) / 'generation'
    completion = json.loads((directory / 'completion.json').read_text())
    capture = completion['native_capture']
    if not completion['completed'] or completion['model_responses'] != 9:
        raise ValueError('All nine original native responses required')
    data = json.loads(Path(spec['input']).read_text())
    rows = [json.loads(line) for line in (directory / 'outputs.jsonl').read_text().splitlines()]
    if len(rows) != 9 or [r['call'] for r in rows] != [1]*6+[2,3,4]:
        raise ValueError('Original B6 plus three B1 calls required')
    for row, request in zip(rows, data['requests']+data['requests'][:3], strict=True):
        if row['index'] != request['index'] or row['actual_prompt_token_ids'] != request['prompt_token_ids'] or not 1 <= len(row['token_ids']) <= 512 or row['metrics']['is_corrupted'] or row['metrics']['num_preemptions']:
            raise ValueError('Native request work differs')
    from gates import compare_native_target
    compare_native_target(rows[-1], json.loads(Path(spec['reference']).read_text()))
    expected = dict(data['config'],worker_cls='native_worker.NativeBoundaryWorker',
        worker_extension_cls='inference_e2b_native_state.E2BNativeStateProbe')
    if completion['config'] != expected:
        raise ValueError('Original settings and state extension required')
    if capture != dict(native335_exact=True,replay_count=334,
            actual_position=len(rows[-1]['actual_prompt_token_ids'])+333,
            materialized_boundaries=6,Mirage_executed=False):
        raise ValueError('Original335 and actual334 device replays required')
    return capture


def outer(spec, path, expected):
    base.outer(spec, path, expected)
    result = validate_generation(spec)
    base.write(Path(spec['output'])/'completion.json',dict(completed=True,
        native_capture=result,full_quality=False,speed_qualified=False,GPU_successors_admitted=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('worker','check'))
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--spec-sha256',required=True)
    args = parser.parse_args()
    spec = read_spec(args.spec,args.spec_sha256)
    if args.mode == 'worker':
        for path, expected in spec['image_sources'].items():
            if base.sha(path) != expected:raise ValueError('Pinned image source changed')
        import state_controller
        state_controller.worker(argparse.Namespace(output=Path('/out/generation'),reference=spec['reference']),
            json.loads(Path(spec['input']).read_text()))
    else:
        print(json.dumps(dict(passed=True,source_pins=len(spec['source_sha256']),GPU_calls=0)))
