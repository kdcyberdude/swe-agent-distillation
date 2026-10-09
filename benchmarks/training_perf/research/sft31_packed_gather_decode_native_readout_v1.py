"""CPU-only six-rank paired total-path readout; no training or wire-rate claims."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(ok, text):
    if not ok:
        raise ValueError(text)


def analyze(job):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    job = Path(job).resolve()
    recipe, launch, receipt = [json.loads((job / name).read_text()) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(receipt['exit_code'] == 0 and not receipt['timed_out'] and not receipt.get('resource_violation'), 'Component did not finish normally')
    require(sha(job / 'job.json') == launch['job_sha256'] and recipe['source_sha256'] == launch['source_sha256'], 'Queue source recipe changed')
    evidence = {str(job / name): sha(job / name) for name in ('job.json', 'launch.json', 'receipt.json')}
    for path, digest in recipe['source_sha256'].items():
        archive = job / 'sources' / digest
        require(sha(archive) == digest, 'Archived source changed: ' + path)
        evidence[str(archive)] = digest
    reports = [json.loads((job / f'worker/rank{rank}.report.json').read_text()) for rank in range(6)]
    summaries = {}
    for rank, report in enumerate(reports):
        require(report['rank'] == rank and report['status'] == 'component_complete'
                and report['gather_decode_weight_bytes_exact'] and not report['BF16_reduced_precision_reduction']
                and report['allocator_peak_bytes'] <= 2 * 2**30
                and report['peaks']['added_NVML_bytes'] <= 4 * 2**30
                and report['peaks']['RSS_bytes'] <= 8 * 2**30
                and report['worker_wall_seconds'] <= 75, 'Rank representation/resource gate failed')
        for case in ('T1024', 'T2047'):
            item = report['cases'][case]
            arrays = load_file(item['arrays_path'])
            require(sha(item['arrays_path']) == item['arrays_sha256']
                    and torch.equal(arrays['dense'].view(torch.uint8), arrays['packed_decode_native'].view(torch.uint8))
                    and bool(torch.isfinite(arrays['dense']).all())
                    and item['numerics']['fresh_arms_byte_exact'], 'Actual native arms differ')
            del arrays
            evidence[item['arrays_path']] = item['arrays_sha256']
            rows = item['rank_ABBA_timings']
            require([row['mode'] for row in rows] == ['dense', 'packed_decode_native', 'packed_decode_native', 'dense'], 'ABBA protocol changed')
            for row in rows:
                require(row['actual_gather_calls'] == 1 and row['logical_gather_output_bytes'] == (231211008 if row['mode'] == 'dense' else 65028096), 'Actual weight gather accounting changed')
                spans = [row[name] for name in ('gather_stream_seconds_including_wait', 'unpack_decode_stream_seconds', 'native_all_chunks_stream_seconds')]
                require(all(math.isfinite(v) and v >= 0 for v in spans)
                        and math.isclose(sum(spans), row['CUDA_total_seconds'], rel_tol=1e-5, abs_tol=2e-6), 'CUDA stage sum differs')
        evidence[str(job / f'worker/rank{rank}.report.json')] = sha(job / f'worker/rank{rank}.report.json')
    require(len({report['represented_weight_sha256'] for report in reports}) == 1, 'Represented weight differs by rank')
    for case in ('T1024', 'T2047'):
        maximum = []
        for index in range(4):
            rows = [report['cases'][case]['rank_ABBA_timings'][index] for report in reports]
            maximum.append({'mode': rows[0]['mode'], 'maximum_rank_wall_seconds': max(row['synchronized_total_wall_seconds'] for row in rows),
                            'maximum_rank_CUDA_seconds': max(row['CUDA_total_seconds'] for row in rows)})
        require(all(report['cases'][case]['maximum_rank_ABBA'] == maximum for report in reports), 'Common max-rank totals changed')
        dense = statistics.mean(row['maximum_rank_wall_seconds'] for row in maximum if row['mode'] == 'dense')
        packed = statistics.mean(row['maximum_rank_wall_seconds'] for row in maximum if row['mode'] == 'packed_decode_native')
        summaries[case] = {'chunk_rows': reports[0]['cases'][case]['chunk_rows'], 'maximum_rank_ABBA': maximum,
                           'dense_maxrank_two_capture_mean_seconds': dense, 'packed_decode_native_maxrank_two_capture_mean_seconds': packed,
                           'packed_dense_ratio': packed / dense, 'rate_change_pct': 100 * (dense / packed - 1),
                           'all_rank_fresh_arms_byte_exact': True,
                           'recorded_reference_diagnostics': [report['cases'][case]['numerics'] for report in reports]}
    return {'schema': 'packed_gather_decode_native_totalpath_v1', 'status': 'bounded_component_measured', 'cases': summaries,
            'scope': 'One common actual gate-weight/upstream component; paired max-rank synchronized gather→unpack/decode→nativechunks. No fullSFT integration, exposed overlap, wire traffic or statistical confidence proof.',
            'absolute_accuracy_gate': reports[0]['absolute_accuracy_gate'], 'training_quality': 'unmeasured',
            'whole_training_speedup': None, 'physical_PCIe_GB_s': None, 'whole_update_DRAM_GB_s': None,
            'evidence_sha256': evidence}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.job)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({'status': report['status'], 'cases': report['cases']}))
