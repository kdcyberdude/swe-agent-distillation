"""CPU-only metadata lineage audit; no outcomes, fixes or verifier inputs."""
from collections import Counter
from difflib import SequenceMatcher
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
FIELDS = ('instance_id', 'repo', 'base_commit', 'problem_statement')
THRESHOLDS = {'text_TFIDF_cosine': .60, 'normalized_text_sequence_ratio': .70, 'normalized_title_ratio': .80}
PLAN_SALT = 'grpo-lab-metadata-paired-internal-validation-v1:20261004'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def metadata(source):
    row = {key: source.get(key) for key in FIELDS}
    text = row['problem_statement'] or ''
    title = next((line.strip().lstrip('#').strip() for line in text.splitlines() if line.strip()), '')
    urls = sorted({f'https://github.com/{owner.lower()}/{repo.lower()}/{kind.lower()}/{number}'
        for owner, repo, kind, number in re.findall(
            r'https?://(?:www\.)?github\.com/([^/\s]+)/([^/\s]+)/(issues|pull)/(\d+)', text, re.I)})
    return {**row, 'title': title, 'normalized_title': normalized(title), 'normalized_text': normalized(text), 'issue_urls': urls}


def vectors(rows):
    counts = []
    for row in rows:
        tokens = row['normalized_text'].split()
        counts.append(Counter(tokens + [' '.join(pair) for pair in zip(tokens, tokens[1:])]))
    frequency = Counter(token for count in counts for token in count)
    result = []
    for count in counts:
        values = {token: (1 + math.log(n)) * (1 + math.log((len(rows) + 1) / (frequency[token] + 1)))
                  for token, n in count.items()}
        norm = math.sqrt(sum(value * value for value in values.values()))
        result.append({token: value / norm for token, value in values.items()} if norm else {})
    return result


def reference_numbers(row):
    prefix = 'https://github.com/' + row['repo'].casefold() + '/'
    linked = {url.rsplit('/', 1)[1] for url in row['issue_urls'] if url.startswith(prefix)}
    return linked | set(re.findall(r'(?i)\b(?:related|closes|fixes|resolves|refs?|issue)\s*(?:to\s*)?:?\s*#(\d+)', row['problem_statement'] or ''))


def audit(rows, partitions, numbers):
    feature_vectors = vectors(rows)
    references = [reference_numbers(row) for row in rows]
    pairs = []
    for left_index, right_index in combinations(range(len(rows)), 2):
        left, right = rows[left_index], rows[right_index]
        if left['repo'].casefold() != right['repo'].casefold(): continue
        reasons = []
        if left['base_commit'] and left['base_commit'] == right['base_commit']: reasons.append('same_repo_exact_base_commit')
        if left['normalized_title'] and left['normalized_title'] == right['normalized_title']: reasons.append('same_repo_exact_normalized_title')
        shared_urls = sorted(set(left['issue_urls']) & set(right['issue_urls']))
        if shared_urls: reasons.append('same_repo_shared_issue_URL')
        direct_reference = (right['instance_id'].rsplit('_', 1)[-1] in references[left_index]
                            or left['instance_id'].rsplit('_', 1)[-1] in references[right_index])
        a, b = feature_vectors[left_index], feature_vectors[right_index]
        cosine = sum(value * b.get(token, 0) for token, value in a.items())
        text_ratio = SequenceMatcher(None, left['normalized_text'], right['normalized_text'], autojunk=False).ratio()
        title_ratio = SequenceMatcher(None, left['normalized_title'], right['normalized_title'], autojunk=False).ratio()
        if (cosine >= THRESHOLDS['text_TFIDF_cosine'] or text_ratio >= THRESHOLDS['normalized_text_sequence_ratio']
                or title_ratio >= THRESHOLDS['normalized_title_ratio']): reasons.append('high_similarity_metadata_candidate')
        pairs.append({'tasks': [{'task_number': numbers[row['instance_id']], 'instance_id': row['instance_id'],
                      'partition': partitions[row['instance_id']], 'title': row['title'][:220]} for row in (left, right)],
                      'repo': left['repo'], 'cross_partition': partitions[left['instance_id']] != partitions[right['instance_id']],
                      'reasons': reasons, 'shared_issue_urls': shared_urls, 'direct_in_corpus_reference': direct_reference, 'text_TFIDF_cosine': cosine,
                      'normalized_text_sequence_ratio': text_ratio, 'normalized_title_ratio': title_ratio})
    exact_cross = [pair for pair in pairs if pair['cross_partition'] and any(reason != 'high_similarity_metadata_candidate' for reason in pair['reasons'])]
    similar_cross = [pair for pair in pairs if pair['cross_partition'] and 'high_similarity_metadata_candidate' in pair['reasons']]
    direct_cross = [pair for pair in pairs if pair['cross_partition'] and pair['direct_in_corpus_reference']]
    training5 = sorted([pair for pair in pairs if any(task['task_number'] == 5 for task in pair['tasks'])],
                       key=lambda pair: (-pair['text_TFIDF_cosine'], -pair['normalized_title_ratio']))
    return {'same_repo_pairs_scored': len(pairs), 'exact_rule_cross_partition': exact_cross,
            'high_similarity_cross_partition_candidates': similar_cross,
            'direct_reference_cross_partition_candidates': direct_cross,
            'TRAIN5_cross_partition_rule_or_similarity_candidates': [pair for pair in training5 if pair['cross_partition'] and pair['reasons']],
            'TRAIN5_top_metadata_neighbors': training5[:8],
            'all_exact_rule_pairs': [pair for pair in pairs if any(reason != 'high_similarity_metadata_candidate' for reason in pair['reasons'])]}


def build():
    paths = [ROOT / 'data/tasks.jsonl', ROOT / 'benchmarks/task_ids.json', LAB / 'configs/evaluation_contract_v2.json', Path(__file__),
             LAB / 'tests/test_evaluation_metadata_lineage_v1.py']
    contract = json.loads(paths[2].read_text())
    numbers = {identity: number for number, identity in enumerate(json.loads(paths[1].read_text()), 1)}
    rows = []
    for line in paths[0].open():
        source = json.loads(line)
        rows.append(metadata(source))
        del source
    partitions, descriptions = {}, {}
    for partition, clusters in contract['partitions'].items():
        for cluster in clusters:
            for task in cluster['tasks']:
                assert task['instance_id'] not in partitions and task['task_number'] == numbers[task['instance_id']]
                partitions[task['instance_id']] = partition
                descriptions[task['instance_id']] = {**task, 'cluster_id': cluster['cluster_id']}
    assert set(partitions) == {row['instance_id'] for row in rows} and len(rows) == 129
    assert numbers['fastapi_14301'] == 5 and partitions['fastapi_14301'] == 'train'
    for path in paths[:2]: assert sha(path) == contract['source_sha256'][str(path.relative_to(ROOT))]
    findings = audit(rows, partitions, numbers)
    blocked = {task['instance_id'] for pair in findings['exact_rule_cross_partition'] + findings['direct_reference_cross_partition_candidates'] for task in pair['tasks']}
    selected = []
    for repository in ('fastapi/fastapi', 'Textualize/rich'):
        candidates = [row for row in rows if row['repo'] == repository and partitions[row['instance_id']] == 'validation'
                      and descriptions[row['instance_id']]['strict_calibration'] and row['instance_id'] not in blocked]
        chosen = min(candidates, key=lambda row: hashlib.sha256((PLAN_SALT + ':' + row['instance_id']).encode()).hexdigest())
        selected.append(descriptions[chosen['instance_id']])
    pins = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    report = {'schema_version': 1, 'kind': 'evaluation_metadata_lineage_audit_v1', 'source_sha256': pins,
        'metadata_fields_used': list(FIELDS), 'patch_test_patch_verifier_fields_used': False, 'outcome_files_read': False,
        'actor_payload_emitted': False, 'task_count': len(rows), 'partition_counts': dict(Counter(partitions.values())),
        'thresholds_fixed_in_source': THRESHOLDS, 'method': 'Same-repository exact base/title/GitHub issue or pull URL; all same-repository pairs scored by full normalized text unigram+bigram log-TF/IDF cosine and SequenceMatcher, plus title similarity.',
        'similarity_scope': 'Heuristic candidates, not proof of shared defect; boilerplate can inflate scores. No patch comparison, upstream history browsing or external provenance proof.',
        **findings, 'original_final_generalization_gate': contract['final_generalization_gate'],
        'prior_exposure': contract['prior_exposure'], 'internal_holdout_only': True, 'external_clean_holdout_claim': False,
        'frozen_contract_modified': False, 'test_outcomes_opened': False,
        'generalization_limits': ['Historical corpus/base-model/local-agent exposure unresolved.',
            'Metadata-only evidence cannot rule out hidden same-defect upstream or patch-level relationships.',
            'Similarity candidates require issue-text adjudication; no split changes based on acting outcomes.',
            'Any confirmed new cross-partition lineage needs a new contract version and explicit affected historical accounting.',
            'No sustained SRE recovery or safe-remediation claim from grader-resolved Boolean alone.']}
    plan = {'schema_version': 1, 'kind': 'prespecified_metadata_paired_internal_validation_v1', 'source_sha256': pins,
        'selection_rule': 'One strict validation task per FastAPI/Rich, minimum SHA256(fixed salt:instance_id), excluding exact-rule and direct-reference cross-partition lineage candidates; no acting outcome input.',
        'selection_salt': PLAN_SALT, 'tasks': selected, 'seeds': [2026100600, 2026100601],
        'arms': ['unchanged_BASE', 'final_verified_six_iteration_checkpoint'],
        'execution_order': ['seed600_BASE_then_candidate', 'seed601_candidate_then_BASE'],
        'attempt_count': 8, 'incident_cluster_count': 2, 'training_input': False, 'test_used': False,
        'call_budget': 24, 'requested_output_tokens': 2048, 'compaction_trigger_tokens': 8192,
        'combined_token_ceiling': 32768, 'output_room_rule': contract['protocol']['output_room_rule'],
        'grader_version': contract['protocol']['grader_version'], 'metric': 'grader_resolved',
        'reset': 'Fresh equivalent task snapshot per attempt; pair both arms by task/seed and frozen harness/grader/budgets.',
        'admission': 'ROOT only; actual six-iteration training/real export/fresh resume/nonzero updated actor/current-head/native geometry/source/owner gates must pass; metadata candidates affecting selected tasks must be adjudicated before validation.',
        'failure_policy': 'No reward-based retry or task substitution; task timeouts count as failure, infrastructure failures retained separately; no retries in this small plan.',
        'uncertainty': 'Two incident clusters only; publish raw paired counts and per-incident differences. Do not treat four seeds or eight arm attempts as independent incidents.',
        'prior_exposure': contract['prior_exposure'], 'internal_holdout_only': True,
        'external_clean_holdout_claim': False, 'heldout_improvement_verified': False,
        'component_speed_or_validation_latency_is_wholecycle_50percent_claim': False, 'runtime_launched': False}
    return report, plan


def main():
    report, plan = build()
    for name, value in (('evaluation_metadata_lineage_audit_v1.json', report),
                        ('prespecified_metadata_paired_internal_validation_v1.json', plan)):
        path = LAB / 'reports' / name
        with path.open('x') as stream: json.dump(value, stream, indent=2, sort_keys=True); stream.write('\n')
        print(json.dumps({'path': str(path.relative_to(ROOT)), 'sha256': sha(path)}))


if __name__ == '__main__': main()
