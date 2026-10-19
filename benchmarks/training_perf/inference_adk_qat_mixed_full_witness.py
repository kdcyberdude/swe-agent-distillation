"""Qualify mixed FULL capture with the original uniform-decode path preserved."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from inference_adk_qat_attention_probe import run
import inference_adk_qat_graph_witness as base

MODE = 'FULL_AND_PIECEWISE'
EXTENSIONS = dict(control='inference_adk_qat_graph_worker.GraphDispatchWorkerExtension',
    candidate='inference_adk_qat_mixed_full_worker.MixedFullWorkerExtension')


def compare_phases(control, candidate):
    for value in (control, candidate):
        if len(value['responses']) != 9:
            raise ValueError('Require the eight original cases and actual one-query cached prefill')
        row = value['responses'][-1]
        ids = row['output_token_ids']
        if (row['case'] != 'cached_one_query17' or row['cap'] != 17
                or row['temperature'] != 0. or row['top_p'] != 1. or row['seed'] != 42
                or row['prompt_tokens'] != value['responses'][0]['prompt_tokens']+9
                or row['prompt_tokens']-row['cached_tokens'] != 1
                or not 0 < len(ids) <= 17 or any(type(t) is not int or t < 0 for t in ids)
                or row['finish_reason'] not in ('length', 'stop')):
            raise ValueError('The additional case must exercise exactly one uncached prompt query')
    result = base.compare_phases(dict(control, responses=control['responses'][:8]),
        dict(candidate, responses=candidate['responses'][:8]), expected_modes=dict(control=MODE, candidate=MODE))
    last_equal = (control['responses'][-1]['output_token_ids'] == candidate['responses'][-1]['output_token_ids']
                  and control['responses'][-1]['finish_reason'] == candidate['responses'][-1]['finish_reason'])
    result.update(passed=result['passed'] and last_equal, one_query_emitted_ID_and_stop_equality=last_equal)
    for value, enabled in ((control, False), (candidate, True)):
        observed = value['dispatch']
        policy = observed['mixed_full_policy']
        if policy['enabled'] != enabled:
            raise ValueError('Actual V2 mixed-graph policy differs')
        if not any(r['uniform_token_count'] == 1 and r['calls'] > 0 for r in observed['replay_records']):
            raise ValueError('Require actual original uniform-decode FULL replay calls')
        if enabled:
            if (not policy['uniform_graphs_preserved'] or not policy['query_length_paths_preserved']
                    or not policy['original_piecewise_captures_preserved'] or policy['original_piecewise_graphs'] != 35
                    or policy['original_uniform_graphs'] != 19 or policy['added_mixed_graphs'] != 53
                    or policy['single_query_mixed_graphs'] != 19 or policy['multi_query_mixed_graphs'] != 34
                    or policy['capture_token_counts'] != base.GRAPH_SIZES):
                raise ValueError('Original uniform graph objects/order or mixed capture plan differs')
            if not any(r['uniform_token_count'] is None and r['calls'] > 0
                       and r['max_query_len'] > 1 and 17 <= r['padded_tokens'] <= 256 for r in observed['replay_records']):
                raise ValueError('Require actual general mixed FULL replay calls')
            if not any(r['uniform_token_count'] is None and r['max_query_len'] == 1
                       and r['calls'] > 0 for r in observed['replay_records']):
                raise ValueError('Require actual one-query-prefill FULL replay calls')
        required = 'FULL' if enabled else 'PIECEWISE'
        if not any(r['mode'] == required and not r['uniform_decode'] and r['input_max_query_len'] == 1
                   and r['calls'] > 0 for r in observed['records']):
            raise ValueError('Actual one-query prefill did not exercise the expected policy')
        if not enabled and any(r['uniform_token_count'] is None for r in observed['replay_records']):
            raise ValueError('Control must retain its original uniform-only full graphs')
    return result


def worker(capture, reference, output):
    output.mkdir(exist_ok=False)
    for name in EXTENSIONS:
        subprocess.run([sys.executable, str(Path(__file__)), '--worker', '--phase', name,
            '--capture', str(capture), '--reference', str(reference), '--output', str(output/name)],
            check=True, timeout=175)
    control, candidate = [json.loads((output/name/'phase.json').read_text()) for name in EXTENSIONS]
    result = compare_phases(control, candidate)
    result.update(GPU_UUID=control['GPU_UUID'], control=control, candidate=candidate,
        scope='Native QAT/BF16/local2D/uni/V2/async32K, same128-sequence ceiling,256-token capture bins '
        'and FULL_AND_PIECEWISE compilation setting. Only mixed capture candidates become native general '
        'FULL descriptors, preserving original uniform FULL objects/priority and query-length attention paths. '
        'All original piecewise capture descriptors are also retained, preceding full captures in native order. '
        'All nine matched cold/cache/greedy/sample and one-query-prefill cases must agree. Actual V2 dispatch '
        'plus successful native one-query/multi-query general and uniform full-replay calls required. '
        'This is not a GPU timeline, ADK/HTTP/DP6, task-quality, throughput or MFU qualification.')
    (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    if not result['passed']:
        raise RuntimeError('Mixed-graph policy emitted different IDs/stop reasons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--phase', choices=list(EXTENSIONS))
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker and args.phase:
        base.phase(args.capture, args.reference, args.output, args.phase, mode=MODE,
                   extension=EXTENSIONS[args.phase], one_query=True)
    elif args.worker:
        worker(args.capture, args.reference, args.output)
    else:
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)
