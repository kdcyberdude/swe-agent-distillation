"""Close and retain the successful all-context audit without repeating inference."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[6]
BASE = Path(__file__).resolve().parents[2]
PREP = Path(__file__).resolve().parent
LABEL = 'adk-e2b-qat-q3-actual-all-v3-closure-CPU-20261020-v502-cache'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    report_path = PREP / 'complete_actual_input_retention.json'
    assert not report_path.exists()
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL
    recipe, receipt, launch = [read(job / name) for name in ('job.json', 'receipt.json', 'launch.json')]
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
    assert not receipt['timed_out'] and not receipt.get('resource_violation')
    assert recipe['source_sha256'] == launch['source_sha256']
    for name, digest in recipe['source_sha256'].items():
        assert sha(name) == sha(job / 'sources' / digest) == digest, name
    combined = read(PREP / 'closed_actual_inputs_all_v3_v502_cache.json')
    assert combined['source_sha256'] == sha(ROOT / 'benchmarks/training_perf/inference_adk_qat_query3_actual_all_audit_v3.py')
    summaries, gpu_roots = [], []
    for row in combined['per_architecture']:
        arch = row['architecture']
        assert arch in ('sm120', 'sm89') and row['numerical_gate_passed']
        assert not row['original_model_token_gate_passed']
        assert not row['serving_trial_admitted'] and not row['task_quality_qualified']
        numeric = row['numerical_CPU']
        cases = numeric['cases']
        assert [c['context_index'] for c in cases] == list(range(120))
        assert all(c['passed'] for c in cases) and sum(c['queries'] for c in cases) == 360
        assert not numeric['CUDA_initialized'] and numeric['passed']
        record = BASE / f'runs_query3_actual_all_v3_{arch}_v502_cache'
        gpu_roots.append(record)
        assert read(record / 'closed_audit_v502_cache.json') == row
        payloads = read(record / 'original_result_payload_manifest.json')
        for item in payloads:
            digest, size = hashlib.sha256(), 0
            for name in item['stored_paths']:
                path = record / name
                assert path.is_relative_to(record) and not path.is_symlink()
                assert path.stat().st_size <= 64 * 2**20
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                        size += len(block)
            assert digest.hexdigest() == item['sha256'] and size == item['bytes']
        assert sha(record / 'reference/sampled_FP64.safetensors') == numeric['FP64_sha256']
        assert read(record / 'reference/audit.json') == numeric
        summaries.append(dict(architecture=arch, cases=len(cases), queries=sum(c['queries'] for c in cases),
            valid_KV_min=min(c['valid_KV'] for c in cases), valid_KV_max=max(c['valid_KV'] for c in cases),
            maximum_normalized_RMS={name:max(c['errors'][name]['normalized_RMS_error'] for c in cases)
                for name in ('native', 'query3', 'candidate_to_native')},
            maximum_excess_over_reference_RMS={name:max(c['errors'][name]['max_excess_over_reference_RMS'] for c in cases)
                for name in ('native', 'query3')},
            payload_files=len(payloads), payload_bytes=sum(p['bytes'] for p in payloads),
            own_graph_eager_words_verified=numeric['own_graph_eager_words_verified'],
            all_full_outputs_finite=numeric['all_full_outputs_finite'],
            original_live_candidate_words_verified=numeric['original_live_candidate_words_verified']))
    assert {s['architecture'] for s in summaries} == {'sm120', 'sm89'}
    target = BASE / 'runs_query3_actual_all_v3_CPU_v502_cache'
    target.mkdir(exist_ok=False)
    files = []
    for path in sorted(job.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(job)
        source = path
        # The root-owned original FP64 exports remain mode0600. The producer
        # already streamed exact, hash-verified copies into the retained records.
        if relative.parts[:1] == ('worker',) and relative.suffix == '.safetensors':
            assert relative.parts[1] in ('sm120', 'sm89')
            source = BASE / f'runs_query3_actual_all_v3_{relative.parts[1]}_v502_cache/reference' / path.name
        assert source.stat().st_size == path.stat().st_size <= 32 * 2**20
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output)
        assert sha(output) == sha(source)
        files.append(dict(path=str(relative), bytes=output.stat().st_size, sha256=sha(output),
            copy_source=str(source), original_path=str(path)))
    (target / 'retention_manifest.json').write_text(json.dumps(dict(label=LABEL, receipt=receipt,
        files=files, source_snapshots_verified=True, original_runtime_preserved=True,
        FP64_copy_method='Use the producer hash-verified host copy; original root-owned tensors stay unchanged.'), indent=2)+'\n')
    result = dict(passed=True, CPU_receipt=receipt, CPU_source_pins_verified=len(recipe['source_sha256']),
        CPU_archive_files=len(files), CPU_archive_bytes=sum(f['bytes'] for f in files),
        architectures=summaries, raw_inputs_remain_on_Alex=True, no_GPU_repeat=True,
        original_model_token_gate_passed=False, task_quality_qualified=False, serving_trial_admitted=False,
        scope='All120 captured contexts/all360 queries per architecture passed the original FP64, finite and own-word gates. '
              'Actual valid KV is12123..12126, with a32768 engine ceiling. All raw ledgers are losslessly retained, '
              'including64MiB chunk mappings. This neither resolves full-model token differences nor qualifies quality or MFU.')
    report_path.write_text(json.dumps(result, indent=2)+'\n')
    paths = [p for root in [PREP, target, *gpu_roots] for p in root.rglob('*') if p.is_file()]
    assert len(paths) == len(set(paths))
    manifest = dict(files=sorted(str(p.relative_to(ROOT)) for p in paths), retained_file_count=len(paths),
        retained_bytes=sum(p.stat().st_size for p in paths), source_sha256=sha(__file__))
    (PREP / 'complete_evidence_file_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
