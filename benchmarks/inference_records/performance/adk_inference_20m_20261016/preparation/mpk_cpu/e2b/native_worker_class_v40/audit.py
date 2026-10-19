"""Independent CPU retention/closure of the exact paired native attempt."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from gates import compare_native_target

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
LABEL = 'adk-e2b-native-worker-class-20261017-v40'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value): Path(path).write_text(json.dumps(value, indent=2) + '\n')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '': raise ValueError('CPU-only closure')
    bundle = ART / 'e2b_native_worker_class_candidate_v40'; spec_path = bundle / 'spec.json'
    spec = json.loads(spec_path.read_text()); output = ART / 'e2b_native_worker_class_v40'
    if spec['label'] != LABEL or Path(spec['bundle']).resolve() != bundle.resolve() or Path(spec['output']).resolve() != output / 'auto' or spec['phase'] != 'auto':
        raise ValueError('Only the original V40 paired native attempt may be closed')
    jobdir = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL
    receipt = json.loads((jobdir / 'receipt.json').read_text())
    if receipt['label'] != LABEL: raise ValueError('Terminal receipt belongs to a different native attempt')
    job = json.loads((jobdir / 'job.json').read_text())
    if job['label'] != LABEL or job['command'][-3:] != [str(spec_path), '--spec-sha256', sha(spec_path)]:
        raise ValueError('Terminal job does not bind the exact V40 spec')
    retained = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_worker_class_v40'
    retained.mkdir(exist_ok=False)
    files = [(p, p.relative_to(output)) for p in output.rglob('*') if p.is_file() and not any(part in ('cache','__pycache__','tmp') for part in p.relative_to(output).parts)]
    files += [(jobdir / name, Path('queue') / name) for name in ('job.json','launch.json','receipt.json','log.txt') if (jobdir/name).is_file()]
    manifest = []
    for source, relative in files:
        target = retained / relative; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source,target)
        if sha(source) != sha(target): raise ValueError('Retained bytes changed')
        manifest.append(dict(source=str(source),stored_path=str(relative),sha256=sha(target)))
    write(retained / 'retention.json',dict(files=manifest,caches_or_model_weights_retained=False))
    try:
        if receipt['exit_code'] != 0 or receipt['reason'] != 'completed': raise ValueError('Native paired diagnostic did not complete')
        import run as controller
        controller.read_spec(spec_path, sha(spec_path))
        combined = json.loads((output / 'completion.json').read_text())
        if combined['phases'] != ['auto','passthrough'] or combined['responses'] != 18 or not combined['native335_exact_in_both'] or combined['Mirage_executed']:
            raise ValueError('Both original335 controls must complete')
        data = json.loads(Path(spec['input']).read_text()); reference = json.loads(Path(spec['reference']).read_text())
        expected_requests = data['requests'] + data['requests'][:3]
        states = []
        for phase in ('auto','passthrough'):
            directory = output / phase / 'generation'
            completion = json.loads((directory / 'completion.json').read_text())
            if not completion['completed'] or completion['model_responses'] != 9: raise ValueError('Wrong native phase outcome')
            rows = [json.loads(line) for line in (directory / 'outputs.jsonl').read_text().splitlines()]
            if len(rows) != 9 or [r['call'] for r in rows] != [1]*6+[2,3,4]: raise ValueError('Original history incomplete')
            for actual, expected in zip(rows, expected_requests, strict=True):
                if actual['index'] != expected['index'] or actual['actual_prompt_token_ids'] != expected['prompt_token_ids'] or not 1 <= len(actual['token_ids']) <= 512 or actual['metrics']['num_preemptions'] or actual['metrics']['is_corrupted']:
                    raise ValueError('Original native request work differs')
            compare_native_target(rows[-1], reference)
            state = json.loads((directory / 'state/state.json').read_text()); identity = state['identity']
            if identity['uuid'] != spec['uuid'] or identity['seed'] != 42 or identity['prefix_caching'] or identity['enforce_eager'] or identity['context_length'] != 32768:
                raise ValueError('Actual native identity/settings differ')
            expected = dict(data['config'],worker_extension_cls='inference_e2b_native_state.E2BNativeStateProbe')
            if phase == 'passthrough': expected['worker_cls'] = 'native_worker.PassthroughWorker'
            if completion['config'] != expected: raise ValueError('Only explicit native worker class may differ')
            if identity['worker_class'] != ('Worker' if phase == 'auto' else 'PassthroughWorker'):
                raise ValueError('Actual selected worker class differs')
            states.append(state)
        registered_equal = states[0]['tensors'] == states[1]['tensors']
        if not registered_equal: raise ValueError('Registered model state differs between worker-class controls')
        report = dict(completed=True,passed=True,native_target335_in_both=True,native_responses=18,
            registered_state_equal_between_phases=True,registered_tensors=len(states[0]['tensors']),Mirage_executed=False,
            full_quality=False,speed_qualified=False,GPU_successors_admitted=0)
    except Exception as error:
        report = dict(completed=True,passed=False,error_type=type(error).__name__,error=str(error),GPU_successors_admitted=0)
    write(retained / 'closed_audit.json',report); print(json.dumps(report))


if __name__ == '__main__': main()
