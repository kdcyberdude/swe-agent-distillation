"""Reconcile native MTP2/V2 committed target work with five actual responses."""
import argparse
import hashlib
import json
from pathlib import Path

from inference_adk_flops import coefficients
from inference_adk_qat_attention_probe import run, sha
from inference_adk_qat_mtp_compatibility import worker as compatibility_worker
from inference_adk_qat_spec_witness import INPUT_PROCESSOR_SHA, reconcile


def active_view(raw_directory, active_directory, scheduler_sha, committed_sha, *, draft_tokens=2):
    if draft_tokens not in (2, 4):
        raise ValueError('Require the explicit MTP2 or MTP4 ledger')
    paths = list(raw_directory.glob('*.jsonl'))
    if len(paths) != 1:
        raise ValueError('Require one rank-zero native ledger')
    source = paths[0]
    active_directory.mkdir(exist_ok=False)
    target = active_directory/source.name
    digest = hashlib.sha256()
    headers = steps = empty = size = 0
    with source.open('rb') as stream, target.open('xb') as retained:
        for line in stream:
            digest.update(line)
            size += len(line)
            row = json.loads(line)
            if row['type'] == 'metadata':
                if (headers or steps or empty or row['rank'] != 0 or row['speculation'] != f'mtp{draft_tokens}'
                        or row['source_sha256'] != scheduler_sha
                        or row['committed_position_source_sha256'] != committed_sha
                        or row['storage'] != 'preallocated_MAP_SHARED_JSONL'):
                    raise ValueError('Native MTP ledger header/source differs')
                headers += 1
            elif row['type'] == 'step':
                if not headers:
                    raise ValueError('Missing native MTP ledger header')
                if row['start_ns'] == row['end_ns'] == 0:
                    if set(row) != {'type', 'start_ns', 'end_ns'}:
                        raise ValueError('Zero interval is not an unused preallocated record')
                    empty += 1
                    continue
                if empty or not 0 < row['start_ns'] < row['end_ns']:
                    raise ValueError('Invalid or noncontiguous native MTP ledger interval')
                steps += 1
            else:
                raise ValueError('Unexpected native MTP ledger record')
            retained.write(line)
    if headers != 1 or not steps:
        raise ValueError('Missing native MTP committed steps')
    return dict(raw_path=str(source), raw_bytes=size, raw_sha256=digest.hexdigest(),
        active_path=str(target), active_sha256=sha(target), active_steps=steps,
        unused_zero_interval_records=empty,
        scope='Raw preallocated ledger retained intact; metadata and every nonzero interval copied byte-exact.')


def worker(capture, reference, output, *, draft_tokens=2):
    scheduler = 'MtpObservedScheduler' if draft_tokens == 2 else 'Mtp4ObservedScheduler'
    result = compatibility_worker(capture, reference, output,
        scheduler_cls='inference_adk_qat_mtp_scheduler.'+scheduler, draft_tokens=draft_tokens)
    source = Path(__file__).parent
    retained = active_view(output/'step_work', output/'active_step_work',
        sha(source/'inference_adk_qat_mtp_scheduler.py'), sha(source/'inference_adk_qat_spec_scheduler.py'),
        draft_tokens=draft_tokens)
    ledger = coefficients(json.loads(Path('/model/config.json').read_text()))
    audit = reconcile(output/'active_step_work', result['responses'], ledger)
    if audit['completed_requests'] != 5:
        raise ValueError('All five native MTP replies must reconcile independently')
    result.update(committed_positions_qualified=True, reconciliation=audit, retained_ledger=retained,
        request_id_randomization_source_sha256=INPUT_PROCESSOR_SHA,
        scope=f'Five eager/uni/async/native V2 MTP{draft_tokens} calls with standard verification on one original actor '
            'prompt. Original target QAT/BF16, local2D, cache and sampling. Independent native response IDs, '
            'actual cache hits, emitted tokens, final cursors and canonical per-request/aggregate target '
            'FLOPs reconcile with the unchanged committed-position arithmetic. Drafter, rejected and '
            'unused scheduled work receive no useful FLOP credit; all elapsed work remains in wall time. '
            'No task-quality, graph, DP6, throughput, power, bandwidth or useful-MFU qualification.')
    (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.capture, args.reference, args.output)
    else:
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)
