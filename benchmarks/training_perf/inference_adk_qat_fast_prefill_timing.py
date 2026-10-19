"""Matched eager timings on the original five MTP4 controls, without MFU credit."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import inference_adk_qat_fast_prefill_witness as witness


def response(reply, param, case, prompt):
    choice = reply.outputs[0]
    assert reply.prompt_token_ids == prompt
    return dict(case=case[0], cap=param.max_tokens, temperature=param.temperature,
        top_p=param.top_p, seed=param.seed, prompt_tokens=len(prompt),
        cached_tokens=reply.num_cached_tokens, output_token_ids=list(choice.token_ids),
        generated_tokens=len(choice.token_ids), finish_reason=choice.finish_reason,
        metrics=asdict(reply.metrics) if reply.metrics is not None else None)


def identity(rows):
    return [{key: value for key, value in row.items() if key != 'metrics'} for row in rows]


def timed_generate(llm, prompt, params, cases, output, phase):
    group = 'cold' if len(cases) == 4 else 'cached'
    path = output / 'timings.json'
    retained = json.loads(path.read_text()) if path.exists() else []
    first = None
    for repeat in range(4):  # One discarded warm-up, three fixed-work samples.
        if group == 'cold':
            assert llm.reset_prefix_cache()
        start = perf_counter()
        replies = llm.generate([dict(prompt_token_ids=prompt) for _ in cases], params, use_tqdm=False)
        seconds = perf_counter() - start
        assert seconds > 0 and len(replies) == len(cases)
        rows = [response(reply, param, case, prompt)
            for reply, param, case in zip(replies, params, cases, strict=True)]
        same = first is None or identity(rows) == first
        retained.append(dict(phase=phase, group=group, repeat=repeat, warmup=repeat == 0,
            seconds=seconds, responses=rows, repeat_identity_passed=same))
        witness.write(path, retained)
        if not same:
            raise ValueError('Timing repetition changed outputs, stops or cache work; retain partial samples')
        first = identity(rows)
    return replies


def summarize(samples):
    expected = {(name, group, repeat) for name, _ in witness.PHASES
        for group in ('cold', 'cached') for repeat in range(4)}
    assert len(samples) == len(expected)
    assert {(s['phase'], s['group'], s['repeat']) for s in samples} == expected
    assert all(s['warmup'] == (s['repeat'] == 0) and s['repeat_identity_passed'] for s in samples)
    groups = []
    for group in ('cold', 'cached'):
        chosen = {name: [s for s in samples if s['phase'] == name and s['group'] == group and not s['warmup']]
            for name, _ in witness.PHASES}
        reference = identity(chosen['native_before'][0]['responses'])
        matched = all(identity(s['responses']) == reference for rows in chosen.values() for s in rows)
        seconds = {name: median(s['seconds'] for s in rows) for name, rows in chosen.items()}
        generated = sum(r['generated_tokens'] for r in reference)
        uncached = sum(r['prompt_tokens'] - r['cached_tokens'] for r in reference)
        groups.append(dict(group=group, outputs_stops_cache_work_matched=matched,
            median_seconds=seconds,
            speedup_vs_native_before=seconds['native_before'] / seconds['fast_prefill'],
            speedup_vs_native_after=seconds['native_after'] / seconds['fast_prefill'],
            sampled_output_tokens_per_wall_second={k: generated / v for k, v in seconds.items()},
            uncached_prompt_tokens_per_wall_second={k: uncached / v for k, v in seconds.items()},
            generated_tokens_per_sample=generated, uncached_prompt_tokens_per_sample=uncached))
    return dict(passed=all(g['outputs_stops_cache_work_matched'] for g in groups), groups=groups,
        measured_samples=18, warmup_samples=6,
        scope='Blocking generate wall time; original eager five-control replay with three samples per group '
            'and two native controls. Prompt/output rates share total wall time and are not isolated phase '
            'rates. Raw native request timestamps are retained separately. No power/bandwidth, full task '
            'quality, actual32K occupancy, graphs/DP6, executed useful FLOPs or MFU qualification.')


def worker(capture, reference, output):
    witness.worker(capture, reference, output, timing=True)
    summary = summarize(json.loads((output / 'timings.json').read_text()))
    witness.write(output / 'timing_summary.json', summary)
    result = json.loads((output / 'results.json').read_text())
    result['timing_summary'] = summary
    result['passed'] = result['passed'] and summary['passed']
    witness.write(output / 'results.json', result)
    if not result['passed']:
        raise ValueError('Matched timing inputs, outputs, stops or cache work differ')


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
        witness.run(json.loads(args.spec.read_text()), args.output, worker_script=Path(__file__).name)
