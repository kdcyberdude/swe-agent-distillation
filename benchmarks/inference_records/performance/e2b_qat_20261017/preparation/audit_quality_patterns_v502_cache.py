"""Describe the frozen paired quality outcomes without inference or regrading."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import signal

BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/quality_patterns_v502_cache'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request_sha(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


if __name__ == '__main__':
    signal.alarm(30)
    resource.setrlimit(resource.RLIMIT_AS, (256*2**20, 256*2**20))
    os.sched_setaffinity(0, {2})
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    original = BASE/'preparation/quality_MTP4_M32_query5_v411'
    audit_path, spec_path = original/'closed_audit_v413.json', original/'run_spec.json'
    audit, spec = read(audit_path), read(spec_path)
    candidate = BASE/'runs_quality_MTP4_M32_query5_v412'/Path(audit['run']).name/'functional/outputs.jsonl'
    reference = Path(spec['quality']['reference'])
    assert sha(candidate) == audit['outputs_sha256']
    assert sha(reference) == spec['quality']['reference_sha256']
    references = {}
    with reference.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['dataset'], row['index']
            assert key not in references
            choice = row['reply']['choices'][0]
            references[key] = dict(passed=row['passed'], rank=row['rank'], tokens=choice['token_ids'],
                finish=choice['finish_reason'], request_sha256=request_sha(row['request']),
                checkpoint=row['checkpoint_sha256'])
    counts, finish_pairs, seen, discordant, same_tokens_different_score = {}, {}, set(), [], []
    with candidate.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['dataset'], row['index']
            assert key in references and key not in seen
            seen.add(key)
            old = references[key]
            assert row['rank'] == old['rank'] == row['index'] % 6
            assert request_sha(row['request']) == old['request_sha256']
            assert row['checkpoint_sha256'] == old['checkpoint'] == audit['checkpoint_sha256']
            assert row['reference_passed'] == old['passed']
            choice = row['reply']['choices'][0]
            tokens = choice['token_ids']
            same = tokens == old['tokens']
            assert same == row['token_identical']
            passed, ref_passed = row['passed'], old['passed']
            assert type(passed) is bool and type(ref_passed) is bool
            kind = ('both_correct' if passed else 'lost') if ref_passed else ('gained' if passed else 'both_incorrect')
            groups = ['all', 'dataset:'+row['dataset'], 'rank:'+str(row['rank']),
                      'dataset_rank:'+row['dataset']+':'+str(row['rank'])]
            pair = old['finish']+'->'+choice['finish_reason']
            for group in groups:
                counter = counts.setdefault(group, Counter())
                counter.update([kind])
                counter['total'] += 1
                counter['token_identical'] += same
                finish_pairs.setdefault(group, Counter())[kind+':'+pair] += 1
            if passed != ref_passed:
                first = next((i for i, (a, b) in enumerate(zip(old['tokens'], tokens)) if a != b),
                             min(len(old['tokens']), len(tokens)))
                detail = dict(dataset=row['dataset'], index=row['index'], rank=row['rank'], kind=kind,
                    prompt_tokens=row['reply']['usage']['prompt_tokens'], output_cap=row['request']['max_tokens'],
                    reference_tokens=len(old['tokens']), candidate_tokens=len(tokens),
                    reference_finish=old['finish'], candidate_finish=choice['finish_reason'],
                    first_token_difference=first, token_identical=same)
                discordant.append(detail)
                if same:
                    same_tokens_different_score.append(detail)
    assert seen == references.keys() and len(seen) == audit['examples'] == 1501
    for dataset, expected in audit['paired_quality']['benchmarks'].items():
        group = counts['dataset:'+dataset]
        for key in ('total', 'gained', 'lost', 'both_correct', 'both_incorrect'):
            assert group[key] == expected[key]
    aggregate = audit['paired_quality']['aggregate_observed_mix']
    assert counts['all']['gained'] == aggregate['gained'] == 26
    assert counts['all']['lost'] == aggregate['lost'] == 31
    assert len(discordant) == 57
    result = dict(passed=True, counts=counts, finish_pairs=finish_pairs, discordant_cases=discordant,
        same_tokens_different_score=same_tokens_different_score,
        original_paired_quality=audit['paired_quality'],
        source_sha256={str(p): sha(p) for p in (audit_path, spec_path, candidate, reference, Path(__file__))},
        scope='Descriptive strata of the original 1501 fixed pairs; exact request/checkpoint/rank/token/score and gain/loss conservation. No new inference, grading, selected-case quality test, confidence interval, repeat-until-pass or margin change. Rank and cap patterns do not identify a causal kernel effect or prove degradation. The original zero-margin inconclusive verdict remains.')
    with (PREP/'quality_patterns.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, rank_counts={k:v for k,v in counts.items() if k.startswith('rank:')},
        discordant_finish_pairs={k:v for k,v in finish_pairs['all'].items() if k.startswith(('gained:', 'lost:'))},
        same_tokens_different_score=len(same_tokens_different_score)), indent=2))
