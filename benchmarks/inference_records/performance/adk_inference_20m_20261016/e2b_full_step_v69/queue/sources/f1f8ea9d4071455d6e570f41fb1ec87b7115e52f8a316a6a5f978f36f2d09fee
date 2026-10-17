"""Frozen original native control and actual E2B ONEPASS integration screen."""
import argparse
import json
from pathlib import Path
import base

LABEL = 'adk-e2b-full-step-20261017-v69'
OUTPUT = base.ART / 'e2b_full_step_v69'


def read_spec(path, expected):
    spec = base.read_spec(path, expected)
    if spec['label'] != LABEL or Path(spec['output']) != OUTPUT:
        raise ValueError('Only the frozen V69 full-model attempt')
    for name in ('operation_audit', 'compile_audit', 'attention_audit', 'metadata_guard_CPU', 'export_CPU'):
        if not json.loads(Path(spec[name]).read_text())['passed']:
            raise ValueError('Operation/whole-worker/export CPU prerequisites required')
    from runtime_factory_v1.factory import validate_spec
    validate_spec(spec['factory_spec'], spec['source_sha256'][spec['factory_spec']],
        dict(ADK_MPK_ADMITTED=LABEL, CUDA_VISIBLE_DEVICES=base.UUID))
    return spec


def outer(spec, path, expected):
    base.outer(spec, path, expected)
    done = json.loads((OUTPUT / 'generation/integration/completion.json').read_text())
    if not done['passed']:
        raise ValueError('Actual model integration incomplete')
    base.write(OUTPUT / 'completion.json', dict(completed=True, model_integration=done,
        full_quality=False, speed_qualified=False, GPU_successors_admitted=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('worker', 'check'))
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--spec-sha256', required=True)
    args = parser.parse_args()
    spec = read_spec(args.spec, args.spec_sha256)
    if args.mode == 'worker':
        for path, digest in spec['image_sources'].items():
            if base.sha(path) != digest:
                raise ValueError('Pinned image source changed')
        try:
            import state_controller
            state_controller.worker(argparse.Namespace(output=Path('/out/generation'),
                reference=spec['reference'], spec=spec), json.loads(Path(spec['input']).read_text()))
        except BaseException as error:
            base.write(Path('/out/generation/failure.json'), dict(error_type=type(error).__name__,
                error=str(error), full_quality=False, speed_qualified=False))
            raise
    else:
        print(json.dumps(dict(passed=True, source_pins=len(spec['source_sha256']), CUDA_calls=0)))
