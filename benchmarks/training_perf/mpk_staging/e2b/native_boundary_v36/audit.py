"""Independent CPU closure/retention after the exact native diagnostic ends."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
sys.path.insert(0, str(HERE))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value): Path(path).write_text(json.dumps(value, indent=2) + '\n')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '': raise ValueError('CPU-only audit')
    bundle = ART / 'e2b_native_boundary_candidate_v36'
    spec = json.loads((bundle / 'spec.json').read_text())
    label = 'adk-e2b-native-boundary-20261017-v36'
    if spec['label'] != label or Path(spec['bundle']).resolve() != bundle.resolve() or Path(spec['output']).resolve() != (ART / 'e2b_native_boundary_v36').resolve():
        raise ValueError('Only the original frozen V36 spec/bundle/output may be closed here')
    jobdir = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / spec['label']
    receipt = json.loads((jobdir / 'receipt.json').read_text())
    if receipt['label'] != label:
        raise ValueError('Terminal receipt belongs to a different native attempt')
    out = Path(spec['output'])
    retained = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_boundary_v36'
    retained.mkdir(exist_ok=False)
    # Preserve terminal attempts, including errors and partial native responses.
    files = [(p, p.relative_to(out)) for p in out.rglob('*') if p.is_file() and 'cache' not in p.relative_to(out).parts and '__pycache__' not in p.parts]
    files += [(jobdir / n, Path('queue') / n) for n in ('job.json', 'launch.json', 'receipt.json', 'log.txt') if (jobdir / n).is_file()]
    manifest = []
    for source, relative in files:
        target = retained / relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(source) != sha(target): raise ValueError('Retained bytes differ')
        manifest.append(dict(source=str(source), stored_path=str(relative), sha256=sha(target)))
    write(retained / 'retention.json', dict(files=manifest, caches_or_model_weights_retained=False))
    try:
        if receipt['exit_code'] != 0 or receipt['reason'] != 'completed': raise ValueError('Native diagnostic did not complete')
        generation = out / 'generation'
        completion = json.loads((generation / 'completion.json').read_text())
        if not completion['native335_exact'] or completion['Mirage_executed']: raise ValueError('Wrong native-only outcome')
        rows = [json.loads(line) for line in (generation / 'native_controls.jsonl').read_text().splitlines()]
        reference = json.loads(Path(spec['reference']).read_text())
        if len(rows) != 9 or [r['call'] for r in rows] != [1] * 6 + [2, 3, 4]: raise ValueError('Original warm-up history incomplete')
        target = rows[-1]
        for name in ('token_ids', 'text', 'finish_reason', 'stop_reason'):
            if name in reference and target[name] != reference[name]: raise ValueError('Original335 target differs: ' + name)
        if any(r['metrics']['num_preemptions'] or r['metrics']['is_corrupted'] for r in rows): raise ValueError('Bad native work')
        identity = json.loads((generation / 'identity.json').read_text())[0]
        if identity['uuid'] != spec['uuid'] or identity['seed'] != 42 or identity['prefix_caching'] or identity['enforce_eager'] or identity['context_length'] != 32768:
            raise ValueError('Actual original worker/config identity differs')
        allowed = {r['sha256'] for r in json.loads((bundle / 'inventory.json').read_text())}
        cache = json.loads(Path(spec['cache_manifest']).read_text())
        cubins = {r['sha256'] for r in cache['files'] if r['relative'].endswith('.cubin')}
        bindings = json.loads((generation / 'bindings.json').read_text())
        actual = {(r['layer'], r['kind']): r for r in bindings if 'layer' in r}
        if set(actual) != {(i, k) for i in (0, 15) for k in ('norm_output', 'gate_output', 'gelu_output')}: raise ValueError('Actual six layer-bound observations missing')
        for row in (r for r in bindings if 'layer' in r):
            kind = row['kind']
            if row['wrapper_sha256'] not in allowed or not row['original_weight_pointer'] or not row['native_buffer_pointer']:
                raise ValueError('Original loaded source/weight/buffer binding missing')
            if kind != 'gate_output' and row['native_cubin_sha256'] not in cubins:
                raise ValueError('Actual native binary absent from original closed compiler cache')
        import torch
        values = torch.load(generation / 'materialized_BF16.pt', map_location='cpu', weights_only=True)
        if len(values) != 6: raise ValueError('Wrong materialized capture count')
        for layer, width in ((0, 12288), (15, 24576)):
            for kind, columns in (('norm_output', 1536), ('gate_output', width), ('gelu_output', width // 2)):
                row = values[f'layer{layer}.{kind}']; value = row['value']
                if value.dtype != torch.bfloat16 or tuple(value.shape) != (1, columns) or not torch.isfinite(value).all().item(): raise ValueError('Actual BF16 snapshot differs')
                if row['count'] != 334 or row['epoch'] != 1 or row['position'] != len(target['actual_prompt_token_ids']) + 333 or not row['captured'] or row['count'] <= row['armed_host_calls']:
                    raise ValueError('Device replay/request/epoch proof fails')
        report = dict(completed=True, passed=True, original335_exact=True, captured_boundaries=6, actual_original_cached_cubins=True,
            Mirage_executed=False, full_numerical_gate=False, full_quality=False, GPU_successors_admitted=0)
    except Exception as error:
        report = dict(completed=True, passed=False, error_type=type(error).__name__, error=str(error), GPU_successors_admitted=0)
    write(retained / 'closed_audit.json', report)
    print(json.dumps(report))


if __name__ == '__main__': main()
