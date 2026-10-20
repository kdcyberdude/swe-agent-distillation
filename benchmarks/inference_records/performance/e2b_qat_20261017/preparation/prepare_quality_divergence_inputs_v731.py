"""Freeze label-blind, same-prefix numerical inputs; admit no model execution."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
WORK = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/quality_divergence_v731')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (768 * 2**20,) * 2)
    signal.alarm(45)
    selection = HERE / 'quality_pair_closure_v716/divergence_selection_v729.json'
    chosen = read(selection)
    assert chosen['model_or_GPU_admitted'] is False
    assert sha(chosen['source']) == chosen['source_sha256']
    sources, cohorts = {}, {}
    for name in ('quality_native_AA_v710', 'quality_MTP2_native_control_v692'):
        closed = read(HERE / name / 'closed_audit_v705.json')
        assert closed['passed'] and closed['full_corpus_complete']
        spec = read(HERE / name / 'run_spec.json')
        path = Path(spec['records']) / Path(closed['run']).name / 'functional/outputs.jsonl'
        assert sha(path) == closed['outputs_sha256']
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        cohorts[name] = {(row['dataset'], row['index']): row for row in rows}
        assert len(rows) == len(cohorts[name]) == 1501
        sources[str(path)] = dict(sha256=sha(path), bytes=path.stat().st_size)
    requests = []
    for row in chosen['cases']:
        key = row['dataset'], row['index']
        native, candidate = [cohorts[name][key] for name in cohorts]
        assert native['rank'] == candidate['rank'] == row['rank'] == row['index'] % 6
        assert native['request'] == candidate['request']
        assert native['checkpoint_sha256'] == candidate['checkpoint_sha256']
        tokens = [item['reply']['choices'][0]['token_ids'] for item in (native, candidate)]
        count = row['common_prefix_tokens']
        assert tokens[0][:count] == tokens[1][:count]
        if row['role'] == 'first_actual_token_divergence':
            assert count < min(map(len, tokens)) and tokens[0][count] != tokens[1][count]
        else:
            assert row['role'] == 'token_identical_control' and tokens[0] == tokens[1] and count == 0
        prompt = native['prompt_token_ids'] + tokens[0][:count]
        assert prompt and len(prompt) + 1 <= 32768
        assert all(type(token) is int and token >= 0 for token in prompt)
        requests.append(dict(**row, original_prompt_tokens=len(native['prompt_token_ids']),
            prompt_token_ids=prompt, parameters=dict(temperature=0., seed=42, max_tokens=1),
            checkpoint_sha256=native['checkpoint_sha256']))
    assert len(requests) == 18
    for rank in range(6):
        subset = [row for row in requests if row['rank'] == rank]
        assert len(subset) == 3 and sum(row['role'] == 'first_actual_token_divergence' for row in subset) == 1
    WORK.mkdir()
    target = WORK / 'requests.jsonl'
    with target.open('x') as stream:
        for row in requests:
            stream.write(json.dumps(row) + '\n')
    result = dict(prepared=True, requests=str(target), requests_sha256=sha(target),
        request_bytes=target.stat().st_size, examples=len(requests), original_rank_routing=True,
        sources=sources, selection=str(selection), selection_sha256=sha(selection),
        source_sha256=sha(__file__), original_frozen_benchmark_caps_unchanged=True,
        GPU_or_model_execution=False, quality_or_performance_qualified=False,
        scope='Eighteen label-blind numerical inputs only, one earliest actual shared-prefix divergence '
              'and two token-identical controls per physical replica. Recompute the common represented '
              'context and observe a single next token; this changes the diagnostic computation from '
              'a cached decode to a prefill and cannot reproduce or attribute the full original trajectory. '
              'No answers, tests, passed labels or expected next tokens enter requests. This is not '
              'another frozen benchmark generation or quality qualification. A model probe still requires '
              'source/cost/admission and observation-neutrality guards.')
    for path in [WORK / 'manifest.json', HERE / 'quality_divergence_v731/inputs_manifest.json']:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(json.dumps({key: result[key] for key in ('prepared', 'examples', 'request_bytes', 'GPU_or_model_execution')}))


if __name__ == '__main__':
    main()
