"""Retain both head probes and independently check their full-vocabulary reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP = BASE / 'preparation/head_precision_operation_v747'
CHECKPOINT = Path('/alex/gemma_swe_artifacts/models/gemma-4-e2b-it-qat-w4a16-ct/model.safetensors')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def tensor_sha(value):
    import torch
    return hashlib.sha256(memoryview(value.contiguous().view(torch.uint8).numpy())).hexdigest()


def errors(reference, actual, reported):
    import torch
    assert reference.shape == actual.shape and reference.dtype == torch.float64
    assert torch.isfinite(reference).all() and torch.isfinite(actual).all()
    delta = reference - actual.double()
    maximum = float(delta.abs().max())
    rms = float(torch.linalg.vector_norm(delta)) / math.sqrt(delta.numel())
    normalized_max = maximum / max(1., float(reference.abs().max()))
    normalized_rms = rms / max(1., float(torch.linalg.vector_norm(reference)) / math.sqrt(reference.numel()))
    for key, value in [('max_absolute_error', maximum), ('RMS_error', rms),
                       ('normalized_max_error', normalized_max), ('normalized_RMS_error', normalized_rms)]:
        assert math.isclose(value, reported[key], rel_tol=1e-10, abs_tol=1e-12), (key, value, reported[key])
    cutoff = float(delta.abs().flatten().topk(16).values[-1])
    assert len(reported['largest_errors']) == 16
    coordinates = set()
    for item in reported['largest_errors']:
        index = item['row'], item['column']
        assert index not in coordinates
        coordinates.add(index)
        assert item['reference'] == float(reference[index]) and item['actual'] == float(actual[index])
        assert math.isclose(item['absolute_error'], abs(float(delta[index])), abs_tol=1e-12)
        assert abs(float(delta[index])) >= cutoff - 1e-12
    passed = normalized_max <= 2**-16 and normalized_rms <= 2**-18
    assert passed == reported['FP32_tolerance_passed']
    return dict(max_absolute_error=maximum, RMS_error=rms, normalized_max_error=normalized_max,
                normalized_RMS_error=normalized_rms, FP32_tolerance_passed=passed)


def audit(architecture, rank):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from inference_adk_qat_mtp_compatibility import validate_runtime
    from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA
    spec, recipe = [read(PREP / (architecture + suffix)) for suffix in ('_spec.json', '_job.json')]
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / recipe['label']
    receipt, launch, actual = [read(job / name) for name in ('receipt.json', 'launch.json', 'job.json')]
    assert not receipt['timed_out'] and receipt['finished_utc']
    assert actual == recipe and launch['gpus'] == recipe['gpus'] == [rank]
    assert launch['source_sha256'] == recipe['source_sha256']
    for digest in recipe['source_sha256'].values():
        assert sha(job / 'sources' / digest) == digest
    capture, work = Path(spec['capture']), Path(spec['work']) / 'results'
    manifest = read(capture / 'manifest.json')
    assert sha(capture / 'requests.jsonl') == manifest['requests_sha256']
    assert sha(capture / 'head_protocol.json') == manifest['head_protocol_sha256']
    cases = [json.loads(line) for line in (capture / 'requests.jsonl').read_text().splitlines()]
    assert len(cases) == 3 and {row['rank'] for row in cases} == {rank}
    result = read(work / 'results.json') if (work / 'results.json').exists() else None
    summary = dict(architecture=architecture, physical_rank=rank, exit_code=receipt['exit_code'],
        whole_job_seconds=receipt['wall_seconds'], source_pins_verified=len(recipe['source_sha256']),
        operation_result_available=result is not None, numerical_candidate_passed=False,
        full_model_precision_or_quality_or_MFU_promoted=False)
    if result is not None:
        assert result['GPU_UUID'] == manifest['GPU_UUID'] and result['APC_enabled']
        assert result['checkpoint_sha256'] == CHECKPOINT_SHA == sha(CHECKPOINT)
        assert result['config_sha256'] == CONFIG_SHA == sha(CHECKPOINT.with_name('config.json'))
        assert not result['full_model_precision_changed'] and not result['quality_or_MFU_qualified']
        validate_runtime(result['runtime'], draft_tokens=2)
        rows = [json.loads(line) for line in (work / 'model_calls.jsonl').read_text().splitlines()]
        assert result['observations']['responses'] == rows and len(rows) == 9
        for i, case in enumerate(cases):
            for j, phase in enumerate(('before', 'capture', 'after')):
                row = rows[i * 3 + j]
                assert (row['tag'], row['phase']) == ('case' + str(i), phase)
                assert (row['dataset'], row['index'], row['rank']) == (case['dataset'], case['index'], rank)
                assert row['prompt_token_ids'] == case['prompt_token_ids'] and row['cached_tokens'] == 0
                assert len(row['output_token_ids']) == 1 and len(row['prompt_token_ids']) + 1 <= 32768
                assert row['finish_reason'] in ('stop', 'length')
                assert str(row['output_token_ids'][0]) in row['logprobs']
                assert all(math.isfinite(v) for v in row['logprobs'].values())
        neutral = all(len({(tuple(row['output_token_ids']), row['finish_reason'])
            for row in rows[i * 3:i * 3 + 3]}) == 1 for i in range(3))
        assert neutral == result['observations']['capture_token_neutral']
        operation = result['operation']
        assert operation == read(work / 'head_operation/results.json')
        assert operation['rows'] == 3 and operation['vocabulary'] == 262144
        assert operation['numerical_tolerances'] == dict(normalized_max=2**-16, normalized_RMS=2**-18)
        assert operation['original_head_dtype_restored'] and operation['target_weight_storage_unchanged']
        assert operation['draft_head_dtypes_unchanged'] == result['installed']['draft_head_dtypes']
        assert result['installed']['head_dtype'] == 'torch.bfloat16' and result['installed']['target_only']
        tensors = load_file(work / 'head_operation/actual_head_inputs.safetensors')
        saved = load_file(work / 'head_operation/head_FP64_and_outputs.safetensors')
        hidden = torch.cat([tensors[f'case{i}.hidden'] for i in range(3)])
        assert hidden.dtype == torch.bfloat16 and hidden.shape == (3, 1536)
        assert tensor_sha(hidden) == operation['hidden_sha256']
        for i in range(3):
            immediate = load_file(work / f'captured_head/case{i}.safetensors')
            assert set(immediate) == {'hidden', 'native_logits'}
            for key, value in immediate.items():
                assert torch.equal(value, tensors[f'case{i}.{key}']) and value.dtype == torch.bfloat16
            assert float(immediate['native_logits'][0, rows[i * 3 + 1]['output_token_ids'][0]]) == float(immediate['native_logits'].max())
        with safe_open(CHECKPOINT, framework='pt', device='cpu') as file:
            weight = file.get_tensor('model.language_model.embed_tokens.weight')
            assert weight.dtype == torch.bfloat16 and weight.shape == (262144, 1536)
            assert tensor_sha(weight) == operation['checkpoint_embedding_sha256']
            # A separately blocked FP64 product checks all columns without duplicating
            # the worker's full-sized FP64 weight allocation or saved reference.
            reference = torch.empty((3, 262144), dtype=torch.float64)
            for begin in range(0, 262144, 4096):
                reference[:, begin:begin + 4096] = hidden.double() @ weight[begin:begin + 4096].double().t()
        post_reference = 30. * torch.tanh(reference / 30.)
        reference_differences = {}
        for key, expected in [('FP64_projection', reference), ('FP64_softcapped', post_reference)]:
            actual_ref = saved[key]
            assert actual_ref.dtype == torch.float64 and actual_ref.shape == expected.shape
            normalized = float((expected - actual_ref).abs().max()) / max(1., float(expected.abs().max()))
            assert normalized <= 1e-10
            reference_differences[key] = normalized
        layouts = [('M1_case' + str(i), i, i + 1) for i in range(3)] + [('M3', 0, 3)]
        checked, all_passed = [], True
        assert len(operation['cases']) == 4
        for (name, start, stop), reported in zip(layouts, operation['cases'], strict=True):
            assert reported['layout'] == name
            scores = {}
            passed = True
            for kind, refkey, reportkey in [('raw', 'FP64_projection', 'projection_errors'),
                                           ('post', 'FP64_softcapped', 'softcap_errors')]:
                scores[kind] = {}
                for label in ('native_before', 'FP32', 'native_after'):
                    value = saved[name + '.' + label + '.' + kind]
                    assert value.dtype == (torch.float32 if label == 'FP32' else torch.bfloat16)
                    scores[kind][label] = errors(saved[refkey][start:stop], value, reported[reportkey][label])
                candidate = scores[kind]['FP32']
                passed &= candidate['FP32_tolerance_passed'] and all(candidate[key] <=
                    min(scores[kind]['native_before'][key], scores[kind]['native_after'][key])
                    for key in ('max_absolute_error', 'RMS_error'))
            assert passed == reported['passed']
            equal = all(torch.equal(saved[name + '.native_before.' + kind], saved[name + '.native_after.' + kind]) for kind in ('raw', 'post'))
            captured_equal = all(torch.equal(saved[name + '.native_before.post'][i - start:i - start + 1],
                tensors[f'case{i}.native_logits']) for i in range(start, stop))
            assert equal == reported['native_before_after_equal'] and captured_equal == reported['native_replay_matches_captured']
            checked.append(dict(layout=name, passed=passed, scores=scores, native_repeat_equal=equal,
                                native_replay_matches_captured=captured_equal))
            all_passed &= passed
        assert all_passed == operation['mathematical_gates_passed']
        memory_passed = operation['extra_peak_allocated_bytes'] <= 512 * 2**20
        assert operation['passed'] == (all_passed and memory_passed)
        assert result['passed'] == (operation['passed'] and neutral)
        assert (receipt['exit_code'] == 0) == result['passed']
        if all_passed and neutral:
            assert set(operation['timings']) == {name for name, _, _ in layouts}
            for methods in operation['timings'].values():
                assert set(methods) == {'native_BF16', 'native_FP32_output'}
                for states in methods.values():
                    assert set(states) == {'warm', 'evicted_256MiB'}
                    for samples in states.values():
                        assert len(samples) == 10
                        assert all(0 < sample[key] < 10000 for sample in samples for key in ('GPU_ms', 'wall_ms'))
        else:
            assert operation['timings'] == {}
        summary.update(numerical_candidate_passed=result['passed'], capture_token_neutral=neutral,
            blocked_FP64_reference_normalized_max_differences=reference_differences,
            full_vocabulary_cases=checked, extra_peak_allocated_bytes=operation['extra_peak_allocated_bytes'],
            timings=operation['timings'])
    retain = runpy.run_path(str(BASE / 'preparation/retain_closed_setup_v490.py'))['retain']
    retained = retain(recipe['label'], 'runs_head_precision_' + architecture + '_v747')
    record = BASE / retained['name']
    raw = {}
    sources = [p for p in work.rglob('*') if p.is_file()] if work.exists() else []
    sources += [capture / name for name in ('manifest.json', 'requests.jsonl', 'head_protocol.json')]
    for source in sorted(sources):
        assert not source.is_symlink()
        relative = Path('model_outputs') / source.relative_to(work) if source.is_relative_to(work) else Path('input') / source.name
        target = record / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        stored = []
        with source.open('rb') as stream:
            while chunk := stream.read(64 * 2**20):
                part = target if source.stat().st_size <= 64 * 2**20 else target.with_name(target.name + f'.part{len(stored):03d}')
                with part.open('xb') as out:
                    out.write(chunk)
                assert sha(part) == hashlib.sha256(chunk).hexdigest()
                stored.append(str(part.relative_to(ROOT)))
        digest = hashlib.sha256()
        for path in stored:
            with (ROOT / path).open('rb') as stream:
                while chunk := stream.read(2**20): digest.update(chunk)
        assert digest.hexdigest() == sha(source)
        raw[str(source)] = dict(bytes=source.stat().st_size, sha256=digest.hexdigest(), stored_paths=stored)
    write(record / 'model_output_retention_v756.json', raw)
    summary.update(record=str(record), queue_retention=retained, raw_model_bytes=sum(row['bytes'] for row in raw.values()))
    write(record / 'independent_head_audit_v756.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [audit(arch, rank) for arch, rank in [('sm120', 0), ('sm89', 2)]]
    result = dict(passed=True, independent_audit_complete=True, per_architecture=results,
        numerical_candidate_passed=all(row['numerical_candidate_passed'] for row in results),
        full_model_precision_or_quality_or_MFU_promoted=False,
        scope='Same represented actual BF16 inputs and canonical tied weight. Independently blocked FP64 '
              'all-vocabulary references agree within prospectively declared1e-10 normalized maximum; '
              'original2^-16maximum/2^-18RMS candidate gates remain. All observations/failures retained. '
              'No serving precision, full32K/productionB128, benchmark/task-quality or MFU qualification.')
    write(PREP / 'independent_head_audit_v756.json', result)
    write(args.output / 'completion.json', result)
    print(json.dumps(dict(passed=True, numerical_candidate_passed=result['numerical_candidate_passed'],
        controls=[{k:row[k] for k in ('architecture', 'exit_code', 'numerical_candidate_passed')} for row in results])))
