"""Repeat the native nine-call graph control without changing its execution policy."""
import argparse
import json
from pathlib import Path

from inference_adk_qat_attention_probe import run, sha
import inference_adk_qat_graph_witness as base
from inference_adk_qat_prefill_model_witness import compare

MODE = 'FULL_AND_PIECEWISE'


def compare_repeat(original, repeated):
    fields = ('executor_backend', 'max_num_seqs', 'GPU_UUID', 'requests_sha256',
        'checkpoint_sha256', 'config_sha256', 'native_runner', 'graph_mode', 'graph_sizes',
        'async_scheduling', 'policy')
    if (original['executor_backend'] != 'uni' or original['native_runner'] != 'V2'
            or original['graph_mode'] != MODE or original['graph_sizes'] != base.GRAPH_SIZES
            or any(original[key] != repeated[key] for key in fields)):
        raise ValueError('Require the same original native graph/model/input/device contract')
    for value in (original, repeated):
        observed = value['dispatch']
        if (not observed['installed'] or observed['mixed_full_policy']['enabled']
                or not any(r['mode'] == 'PIECEWISE' and not r['uniform_decode'] for r in observed['records'])
                or any(r['uniform_token_count'] is None for r in observed['replay_records'])
                or not observed['native_full_replays'] or len(value['responses']) != 9):
            raise ValueError('Require unchanged native piecewise prefill and uniform FULL decode')
        for row, (name, cap, temp, top_p) in zip(value['responses'][5:],
                base.MIXED_CASES+base.ONE_QUERY_CASE, strict=True):
            ids = row['output_token_ids']
            suffix = 9 if name == 'cached_one_query17' else 17
            if (row['case'] != name or row['cap'] != cap or row['temperature'] != temp
                    or row['top_p'] != top_p or row['seed'] != 42
                    or row['prompt_tokens'] != value['responses'][0]['prompt_tokens']+suffix
                    or not 0 < row['cached_tokens'] <= row['prompt_tokens']
                    or not 0 < len(ids) <= cap or any(type(t) is not int or t < 0 for t in ids)
                    or row['finish_reason'] not in ('stop', 'length')
                    or (suffix == 9 and row['prompt_tokens']-row['cached_tokens'] != 1)):
                raise ValueError('Native repeat cached request/output contract differs')
    first = compare(original['responses'][:5], repeated['responses'][:5])
    equal = first['emitted_ID_and_stop_equality']+[
        a['output_token_ids'] == b['output_token_ids'] and a['finish_reason'] == b['finish_reason']
        for a, b in zip(original['responses'][5:], repeated['responses'][5:], strict=True)]
    return dict(native_repeat_exact=all(equal), emitted_ID_and_stop_equality=equal, matched_cases=9)


def worker(capture, reference, output):
    settings = json.loads((reference/'witness.json').read_text())
    baseline = reference/'baseline.json'
    if sha(baseline) != settings['baseline_sha256']:
        raise ValueError('Retained original native response bytes changed')
    original = json.loads(baseline.read_text())
    base.phase(capture, reference, output, 'control', mode=MODE, one_query=True)
    repeated = json.loads((output/'phase.json').read_text())
    result = compare_repeat(original, repeated)
    result.update(passed=True, GPU_UUID=repeated['GPU_UUID'], original=original, repeated=repeated,
        promoted=False, quality_qualified=False,
        scope='One predeclared native/native repeat on all nine original cases. Passed means valid collection, '
        'not token equality, task quality or graph-candidate promotion. Retained response IDs are CPU '
        'comparison data only and never enter the model prompts. No serving, tools or MFU measurement.')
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
