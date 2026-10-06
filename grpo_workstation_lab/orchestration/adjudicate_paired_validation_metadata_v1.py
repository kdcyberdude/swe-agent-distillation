"""Bounded metadata-only adjudication for the fixed #5 internal validation."""
from difflib import SequenceMatcher
import json
from pathlib import Path

import audit_evaluation_metadata_lineage_v1 as audit

ROOT, LAB = audit.ROOT, audit.LAB
PLAN = LAB / 'reports/prespecified_metadata_paired_internal_validation_v1.json'
PLAN_SHA = '6998ada0b715a4b46c001057319bb8501e935616e087743c0532f42cf90f55de'


def build():
    assert audit.sha(PLAN) == PLAN_SHA, 'Frozen selection changed'
    plan = json.loads(PLAN.read_text())
    numbers = {identity: number for number, identity in enumerate(json.loads((ROOT / 'benchmarks/task_ids.json').read_text()), 1)}
    selected = {row['instance_id'] for row in plan['tasks']}
    assert selected == {'fastapi_14360', 'rich_3471'}
    candidates = plan['selected_task_other_partition_similarity_candidates']
    wanted = selected | {'fastapi_14301'} | {task['instance_id'] for pair in candidates for task in pair['tasks']}
    rows = {}
    for line in (ROOT / 'data/tasks.jsonl').open():
        source = json.loads(line)
        if source['instance_id'] in wanted:
            rows[source['instance_id']] = audit.metadata({key: source.get(key) for key in audit.FIELDS})
        del source
    assert set(rows) == wanted and numbers['fastapi_14301'] == 5
    train = rows['fastapi_14301']
    decisions = []
    for identity in ('fastapi_14360', 'rich_3471'):
        row = rows[identity]
        same_repo = row['repo'].casefold() == train['repo'].casefold()
        shared = sorted(set(row['issue_urls']) & set(train['issue_urls']))
        exact_base = same_repo and row['base_commit'] == train['base_commit']
        exact_title = same_repo and row['normalized_title'] == train['normalized_title']
        direct = (identity.rsplit('_', 1)[-1] in audit.reference_numbers(train)
                  or train['instance_id'].rsplit('_', 1)[-1] in audit.reference_numbers(row)) if same_repo else False
        assert not (shared or exact_base or exact_title or direct)
        decisions.append({'task_number': numbers[identity], 'instance_id': identity,
            'title': row['title'], 'base_commit': row['base_commit'], 'issue_urls': row['issue_urls'],
            'same_repository_as_actual_TRAIN5': same_repo, 'exact_base_or_title': False,
            'shared_issue_URLs_with_actual_TRAIN5': shared, 'direct_reference_to_actual_TRAIN5': False,
            'normalized_title_ratio_to_TRAIN5': SequenceMatcher(None, row['normalized_title'], train['normalized_title'], autojunk=False).ratio(),
            'adjudication': ('Parameter-model alias extraction/validation versus parameterless dependency scope forwarding; different stated defects and base commits.'
                if same_repo else 'Different repository and stated feature: Rich append_tokens exception versus FastAPI parameterless dependency scope.'),
            'eligible_for_current_TRAIN5_only_internal_pair': True})
    candidate_decisions = []
    for pair in candidates:
        ids = [task['instance_id'] for task in pair['tasks']]
        assert 'rich_3471' in ids and all(rows[identity]['repo'] == 'Textualize/rich' for identity in ids)
        assert pair['shared_issue_urls'] == [] and pair['direct_in_corpus_reference'] is False
        other = next(identity for identity in ids if identity != 'rich_3471')
        candidate_decisions.append({'candidate_task_number': numbers[other], 'instance_id': other,
            'title': rows[other]['title'], 'issue_urls': rows[other]['issue_urls'],
            'current_TRAIN5_lineage_crossing': False,
            'adjudication': ('Broader Rich append family remains ambiguous from metadata alone; distinct issue3479 versus issue3014. Neither is current #5 optimizer data.'
                if other == 'rich_3480' else 'Rich-only metadata similarity; repeated repository/issue URL boilerplate contributes. Not current #5 optimizer data; historical exposure remains unresolved.')})
    paths = [Path(__file__), PLAN, Path(audit.__file__), ROOT / 'data/tasks.jsonl', ROOT / 'benchmarks/task_ids.json',
        LAB / 'configs/evaluation_contract_v2.json']
    return {'schema_version': 1, 'kind': 'paired_internal_validation_selected_metadata_adjudication_v1',
        'status': 'pass_current_TRAIN5_only_internal_scope', 'prespecified_plan': {'path': str(PLAN), 'sha256': PLAN_SHA},
        'actual_optimizer_curriculum': {'task_number': 5, 'instance_id': 'fastapi_14301', 'title': train['title']},
        'selected_tasks': decisions, 'selected_metadata_candidates_adjudicated': candidate_decisions,
        'metadata_fields_used': list(audit.FIELDS), 'outcome_files_read': False, 'patch_test_patch_verifier_fields_used': False,
        'actor_payload_emitted': False, 'selection_changed': False, 'frozen_contract_changed': False,
        'whole_partition_family_clean_claim': False, 'external_clean_holdout_claim': False,
        'historical_local_or_base_model_exposure_resolved': False, 'incident_cluster_count': 2,
        'generalization_limit': 'Two prespecified current-experiment internal incidents only. Preserve #69/#30 crossing and all historical exposure; metadata cannot prove independent upstream ancestry.',
        'source_sha256': {str(path.relative_to(ROOT)): audit.sha(path) for path in paths}}


if __name__ == '__main__':
    print(json.dumps(build(), indent=2, sort_keys=True))
