"""Read-only complete-case accounting across independently closed fixed shards."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_partition import ROOT, HERE, sha, save


def coverage():
    plan_path = HERE/'cast_full_quality_partition_CPU_v2.json'; plan = json.loads(plan_path.read_text())
    expected = [(r['dataset'], r['zero_based_dataset_index']) for g in plan['proposed_shards'] for r in g['cases']]
    assert len(expected) == len(set(expected)) == 1501 and sum(g['original_correct_cases'] for g in plan['proposed_shards']) == 1458
    observed = {}; qualified = {}; reports = []; failures = []; signatures = set()
    for path in sorted(HERE.glob('cast_quality_shard*_closed_audit_v*.json')):
        audit = json.loads(path.read_text()); assert audit['closed']
        receipt = audit['receipt']; label = receipt['label']
        manifest_path = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'job.json'
        manifest = json.loads(manifest_path.read_text()); spec_name = next(p for p in manifest['source_sha256'] if Path(p).name.startswith('cast_quality_shard') and Path(p).name.endswith('_spec.json'))
        spec_path = Path(spec_name); assert sha(spec_path) == manifest['source_sha256'][spec_name]
        spec = json.loads(spec_path.read_text()); assert spec['full_quality_plan_sha256'] == sha(plan_path)
        for digest in manifest['source_sha256'].values():
            assert sha(manifest_path.parent/'sources'/digest) == digest
        settings = dict(image_id=spec['image_id'], overrides={k:v for k,v in spec['overrides'].items() if k != 'port'},
            serving_gpu_uuids=spec['serving_gpu_uuids'], pp_layer_partition=spec['pp_layer_partition'], model_config_sha256=spec['model_config_sha256'],
            weight_bytes=spec['weight_bytes'], weight_mtime_ns=spec['weight_mtime_ns'], quality_admission_sha256=spec['quality_admission_sha256'])
        signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        grades = audit['independent_grades']; losses = [dict(dataset=r['dataset'],index=r['index']) for r in grades if r['original_B1_passed'] and not r['candidate_passed']]
        assert losses == audit['native_correct_candidate_incorrect']; failures.extend(losses)
        valid_segment = audit.get('completed_segment_no_loss_qualified', audit['shard_no_loss_qualified'])
        if valid_segment:
            assert receipt['exit_code'] == 0 and grades and not losses and len(grades) == audit['completed_responses'] <= audit['expected_cases']
        for row in grades:
            key = row['dataset'], row['index']; assert key in expected and key not in observed, 'Never select a preferred duplicate response'
            observed[key] = row
            if valid_segment:
                qualified[key] = row; signatures.add(signature)
        reports.append(dict(path=str(path), sha256=sha(path), label=label, responses=len(grades), completed_segment_qualified=valid_segment, entire_selected_shard_complete=audit['shard_no_loss_qualified'], new_losses=losses))
    assert len(signatures) <= 1, 'Do not combine different proposed inference configurations'
    correct_obligations_covered = sum(r['original_B1_passed'] for r in qualified.values())
    missing = [dict(dataset=k, zero_based_dataset_index=i) for k, i in expected if (k, i) not in qualified]
    complete = not missing and not failures and correct_obligations_covered == 1458
    return dict(full_corpus_complete=not missing, full_quality_qualified=complete, original_cases=1501, required_original_correct_cases=1458,
        first_responses_observed=len(observed), independently_qualified_cases=len(qualified), qualified_original_correct_cases=correct_obligations_covered,
        native_correct_candidate_incorrect=failures, remaining_cases=len(missing), next_unqualified_case=missing[0] if missing else None,
        reports=reports, fixed_partition_sha256=sha(plan_path), configuration_signatures=sorted(signatures),
        sustained_50pct_qualified=False, scope='First recorded responses only. All1501 canonical cases/all1458 original-correct obligations required. No duplicate/reselected answers, no combining different configurations, no600s qualification from quality evidence.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', type=Path)
    args = parser.parse_args(); result = coverage()
    if args.output:
        save(args.output, result)
    print(json.dumps({k:result[k] for k in ('full_quality_qualified', 'first_responses_observed', 'independently_qualified_cases', 'remaining_cases', 'native_correct_candidate_incorrect', 'next_unqualified_case')}))
