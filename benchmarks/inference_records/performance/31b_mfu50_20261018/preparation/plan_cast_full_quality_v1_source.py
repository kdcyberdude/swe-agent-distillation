"""CPU-only complete quality partition; this file does not admit GPU jobs."""
import json
from pathlib import Path

from prepare_partition import HERE, sha, save


def plan():
    spec = json.loads((HERE/'cast_budget_spec_v1.json').read_text()); reference = spec['b1_reference']
    for name, digest in reference['sha256'].items():
        assert sha(Path(name)) == digest
    read = lambda p: [json.loads(line) for line in Path(p).read_text().splitlines()]
    requests = read(spec['reference_requests']); outputs = {(r['dataset'], r['index']): r for r in read(reference['outputs'])}
    grades = {(r['dataset'], r['index']): r['passed'] for r in read(reference['grades'])}
    expected = [(kind, i) for kind, count in (('gsm8k', 1319), ('humaneval', 164), ('retrieval', 18)) for i in range(count)]
    assert [(r['dataset'], r['index']) for r in requests] == expected and set(outputs) == set(grades) == set(expected)
    assert len(expected) == 1501 and sum(grades.values()) == 1458
    # Fixed contiguous groups balance reference lengths without selecting new
    # answers. Outputs/grades remain host-side and never enter model prompts.
    total = sum(len(outputs[k]['token_ids']) for k in expected); target = total/17; bins = [[]]; consumed = 0
    for key in expected:
        if len(bins) < 17 and bins[-1] and consumed >= target*len(bins):
            bins.append([])
        bins[-1].append(dict(dataset=key[0], zero_based_dataset_index=key[1])); consumed += len(outputs[key]['token_ids'])
    flattened = [(r['dataset'], r['zero_based_dataset_index']) for group in bins for r in group]
    assert flattened == expected and len(set(flattened)) == len(flattened) == 1501
    groups = []
    for i, group in enumerate(bins):
        keys = [(r['dataset'], r['zero_based_dataset_index']) for r in group]
        groups.append(dict(shard=i, cases=group, original_correct_cases=sum(grades[k] for k in keys),
                           reference_generated_tokens=sum(len(outputs[k]['token_ids']) for k in keys),
                           natural_generated_token_cap=sum(dict(gsm8k=512, humaneval=1024, retrieval=128)[k[0]] for k in keys)))
    original = HERE.parents[2]/'adk_inference_20m_20261016/preparation/31b_b1_functional_closed_audit_v1.json'
    # Resolve the sibling cohort directly, preserving its independently audited
    # 5266-second original global-B1 run as the measured cost source.
    original = HERE.parent.parent/'adk_inference_20m_20261016/preparation/31b_b1_functional_closed_audit_v1.json'
    old = json.loads(original.read_text()); assert old['full_quality_qualified'] and old['unique_full_examples'] == 1501
    report = dict(CPU_only=True, GPU_jobs_admitted=0, proposed_shards=groups, canonical_coverage_cases=1501, required_original_correct_cases=1458,
        original_order_preserved=True, duplicate_cases=0, reference_generated_tokens=total, maximum_shard_reference_generated_tokens=max(g['reference_generated_tokens'] for g in groups),
        original_native_B1_queue_wall_seconds=old['queue_wall_seconds'], original_native_B1_audit_sha256=sha(original),
        admission='Conditional only: changed-policy performance/canary must independently pass first. Recompute cost from that result, freeze exact serial globalB1/native1K/QAT/BF16/greedy42/naturalcaps/32K placement and policy before admission. Submit bounded work through shared FIFO; no blanket all-shards admission. Stop further evaluation on first original-correct loss; preserve every partial attempt and do not select a better re-run.',
        scope='All original1501 cases and1458-correct obligations, including GSM8K zero-based340. Shard boundaries restart an engine, so this plan cannot claim original single-engine execution-history identity. Public correctness of each predetermined first response remains mandatory. Reference lengths are host scheduling data, never model input. No quality/performance qualification.',
        source_sha256={str(Path(__file__).resolve()): sha(Path(__file__).resolve()), spec['reference_requests']: sha(Path(spec['reference_requests']))} | reference['sha256'])
    save(HERE/'cast_full_quality_partition_CPU_v1.json', report)
    print(json.dumps(dict(CPU_only=True, GPU_jobs_admitted=0, shards=len(groups), cases=1501, original_correct=1458, max_reference_generated_tokens=report['maximum_shard_reference_generated_tokens'])))


if __name__ == '__main__':
    plan()
