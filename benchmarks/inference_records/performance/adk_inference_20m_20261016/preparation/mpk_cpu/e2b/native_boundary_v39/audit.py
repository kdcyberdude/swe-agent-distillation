"""Independent CPU retention/closure of the exact paired native attempt."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from gates import validate_allocation, compare_native_target

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
LABEL = 'adk-e2b-native-allocation-20261017-v39'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value): Path(path).write_text(json.dumps(value, indent=2) + '\n')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '': raise ValueError('CPU-only closure')
    bundle = ART / 'e2b_native_allocation_candidate_v39'; spec_path = bundle / 'spec.json'
    spec = json.loads(spec_path.read_text()); output = ART / 'e2b_native_allocation_v39'
    if spec['label'] != LABEL or Path(spec['bundle']).resolve() != bundle.resolve() or Path(spec['output']).resolve() != output / 'none' or spec['phase'] != 'none':
        raise ValueError('Only the original V39 paired native attempt may be closed')
    jobdir = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL
    receipt = json.loads((jobdir / 'receipt.json').read_text())
    if receipt['label'] != LABEL: raise ValueError('Terminal receipt belongs to a different native attempt')
    job = json.loads((jobdir / 'job.json').read_text())
    if job['label'] != LABEL or job['command'][-3:] != [str(spec_path), '--spec-sha256', sha(spec_path)]:
        raise ValueError('Terminal job does not bind the exact V39 spec')
    retained = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_allocation_v39'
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
        if combined['phases'] != ['none','allocation_only'] or combined['responses'] != 18 or not combined['native335_exact_in_both'] or combined['Mirage_executed']:
            raise ValueError('Both original335 controls must complete')
        data = json.loads(Path(spec['input']).read_text()); reference = json.loads(Path(spec['reference']).read_text())
        expected_requests = data['requests'] + data['requests'][:3]
        for phase in ('none','allocation_only'):
            directory = output / phase / 'generation'
            completion = json.loads((directory / 'completion.json').read_text())
            if not completion['native335_exact'] or completion['phase'] != phase or completion['responses'] != 9 or completion['Mirage_executed']:
                raise ValueError('Wrong native phase outcome')
            rows = [json.loads(line) for line in (directory / 'native_controls.jsonl').read_text().splitlines()]
            if len(rows) != 9 or [r['call'] for r in rows] != [1]*6+[2,3,4]: raise ValueError('Original history incomplete')
            for actual, expected in zip(rows, expected_requests, strict=True):
                if actual['index'] != expected['index'] or actual['actual_prompt_token_ids'] != expected['prompt_token_ids'] or not 1 <= len(actual['token_ids']) <= 512 or actual['metrics']['num_preemptions'] or actual['metrics']['is_corrupted']:
                    raise ValueError('Original native request work differs')
            compare_native_target(rows[-1], reference)
            identity = json.loads((directory / 'identity.json').read_text())[0]
            if identity['uuid'] != spec['uuid'] or identity['seed'] != 42 or identity['prefix_caching'] or identity['enforce_eager'] or identity['context_length'] != 32768:
                raise ValueError('Actual native identity/settings differ')
            config = json.loads((directory / 'worker_config.json').read_text())
            expected = dict(data['config'],worker_cls='native_worker.NativeBoundaryWorker',worker_extension_cls='inference_e2b_native_identity.E2BNativeIdentity')
            if config != expected: raise ValueError('Actual worker configuration differs')
            validate_allocation(json.loads((directory / 'allocation_identity.json').read_text()),phase)
        report = dict(completed=True,passed=True,native_target335_in_both=True,native_responses=18,
            allocation_buffers=25,allocation_bytes=116888,no_observation_activity=True,Mirage_executed=False,
            full_quality=False,speed_qualified=False,GPU_successors_admitted=0)
    except Exception as error:
        report = dict(completed=True,passed=False,error_type=type(error).__name__,error=str(error),GPU_successors_admitted=0)
    write(retained / 'closed_audit.json',report); print(json.dumps(report))


if __name__ == '__main__': main()
