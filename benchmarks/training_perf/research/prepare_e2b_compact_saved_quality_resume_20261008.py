"""Create-only CPU tokenization of the fixed fresh22 and unchanged old44 union."""
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DECISION = HERE / 'e2b-compact-sft-resume-20261008-quality-uncertainty-decision-v1.json'
DECISION_SHA = 'bdfa6aba4d69bfba45774706c97ddcadef44950a622398f5598de42bf55773b2'
OLD = HERE / 'sft-quality-preparation-v1/sft_quality_holdout44_v1.json'
FRESH = HERE / 'e2b-compact-saved-quality-resume-20261008-fresh22-v1.json'
COMBINED = HERE / 'e2b-compact-saved-quality-resume-20261008-combined66-v1.json'
REPORT = HERE / 'e2b-compact-saved-quality-resume-20261008-fixture-proof-v1.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def token_digest(examples):
    return hashlib.sha256(json.dumps([{k: e[k] for k in
        ('input_ids', 'loss_start', 'target_tokens')} for e in examples],
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def main():
    began = time.monotonic()
    if any(p.exists() for p in (FRESH, COMBINED, REPORT)) or sha(DECISION) != DECISION_SHA:
        raise ValueError('Create-only preparation or sealed decision changed')
    decision = json.loads(DECISION.read_text())
    for path, expected in decision['evidence_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned data/source changed: ' + path)
    old = json.loads(OLD.read_text())
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    from prepare_varying import AutoTokenizer, load_protected, rejection_reason, tokenize
    import torch
    torch.set_num_threads(2)
    protected = load_protected()
    if len(protected['ids']) != 129:
        raise ValueError('Canonical protected task pool changed')
    def source_rows(path):
        return [json.loads(line)['source'] for line in Path(path).read_text().splitlines() if line]
    blocked = source_rows(ROOT / 'data/sft_seed/train.jsonl') + source_rows(ROOT / 'data/sft_category_lora/all_train.jsonl')
    blocked += [e['source'] for e in old['examples']]
    blocked_repos = {s['repo'].casefold().removesuffix('.git') for s in blocked}
    blocked_aliases = {s.rsplit('/', 1)[-1] for s in blocked_repos}
    blocked_instances = {s['instance_id'].casefold() for s in blocked}
    blocked_records = {(s['dataset_id'], s['revision'], s['record_id']) for s in blocked}
    episodes = source_rows(ROOT / 'data/sft_category_lora/all_validation.jsonl')
    eligible = [s for s in episodes if s['repo'].casefold().removesuffix('.git') not in blocked_repos
                and s['repo'].casefold().removesuffix('.git').rsplit('/', 1)[-1] not in blocked_aliases
                and s['instance_id'].casefold() not in blocked_instances
                and (s['dataset_id'], s['revision'], s['record_id']) not in blocked_records]
    metadata = decision['fresh_pool']['examples']
    if {s['instance_id'] for s in eligible} != {m['instance_id'] for m in metadata} or len(metadata) != 22:
        raise ValueError('All eligible fresh cases must be retained')
    registry = {(s['dataset_id'], s['revision'], s['record_id']): s for s in eligible}
    base = ROOT / 'models/gemma-4-E2B-it'
    tokenizer_pins = {str(base / name): sha(base / name) for name in
                      ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}
    for path, digest in tokenizer_pins.items():
        if digest != old['provenance'][path]:
            raise ValueError('Original evaluation tokenizer changed')
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    fresh, checks = [], []
    for m in metadata:
        lines = Path(m['source_window_file']).read_text().splitlines(keepends=True)
        line = lines[m['source_window_line'] - 1]
        row = json.loads(line)
        first = next(i for i, text in enumerate(lines, 1)
                     if json.loads(text)['source']['instance_id'] == m['instance_id'])
        if (first != m['source_window_line'] or hashlib.sha256(line.encode()).hexdigest() != m['source_window_line_sha256']
                or registry[(row['source']['dataset_id'], row['source']['revision'], row['source']['record_id'])] != row['source']
                or rejection_reason(row, protected) is not None
                or row['target_turn_index'] != 2 or row['history_messages_dropped'] != 0):
            raise ValueError('Fresh selection/source/admission changed')
        encoded = tokenize(tokenizer, row)
        example = {'source': row['source'], **encoded, 'source_line': m['source_window_line'],
                   'source_line_sha256': m['source_window_line_sha256'], 'source_window_file': m['source_window_file'],
                   'example_id': m['example_id'], 'family': m['family'], 'canonical_task_number': None,
                   'evaluation_only': True}
        fresh.append(example)
        checks.append({**m, 'rendered_target_boundary_verified': True,
                       'tokens_and_mask_sha256': token_digest([example]), 'protected_admission': 'PASS'})
    common = {'format': 'sft_quality_eval_v1', 'role': 'evaluation_only',
              'preparation_source_sha256': sha(Path(__file__)), 'decision_sha256': DECISION_SHA,
              'provenance': {**decision['evidence_sha256'], **tokenizer_pins},
              'tokenizer_references': {'e2b': {Path(p).name: s for p, s in tokenizer_pins.items()}},
              'population_limit': decision['fresh_pool']['cohort_limit']}
    outputs = {}
    for path, examples, scope in ((FRESH, fresh, 'All22 fresh first-assistant cases from20 disjoint category-validation repositories'),
                                  (COMBINED, old['examples'] + fresh, 'Unchanged original44 plus all22 fresh cases; original inconclusive result retained')):
        document = {**common, 'examples': examples, 'global_input_tokens': sum(len(e['input_ids']) for e in examples),
                    'global_target_tokens': sum(e['target_tokens'] for e in examples),
                    'unique_instances': len({e['source']['instance_id'] for e in examples}),
                    'unique_repositories': len({e['source']['repo'] for e in examples}),
                    'tokens_and_masks_sha256': token_digest(examples), 'scope': scope,
                    'original44_fixture_sha256': sha(OLD), 'original44_examples_unchanged': True}
        with path.open('x') as stream:
            json.dump(document, stream, indent=2); stream.write('\n')
        outputs[str(path)] = sha(path)
    combined = json.loads(COMBINED.read_text())
    if combined['examples'][:44] != old['examples'] or (combined['global_input_tokens'], combined['global_target_tokens']) != (104339, 4268):
        raise ValueError('Original44 or combined counts changed')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak > 2 * 1024 ** 3 or torch.cuda.is_initialized():
        raise ValueError('CPU preparation resource guard failed')
    report = {'status': 'CPU_TOKEN_IDS_MASKS_AND_ALL22_ADMISSION_PASS_NO_MODEL_OR_GPU',
              'outputs_sha256': outputs, 'original44_examples_equal': True,
              'old44_tokens_and_masks_sha256': token_digest(combined['examples'][:44]),
              'fresh22_tokens_and_masks_sha256': token_digest(fresh), 'fresh22_cases': 22, 'fresh20_repos': 20,
              'combined66_cases': 66, 'combined43_repos': 43, 'checks': checks,
              'source_sha256': common['provenance'], 'preparation_source_sha256': sha(Path(__file__)),
              'elapsed_seconds': time.monotonic() - began, 'peak_rss_bytes': peak,
              'cpu_affinity': sorted(__import__('os').sched_getaffinity(0)), 'threads': torch.get_num_threads(),
              'CUDA_initialized': False, 'models_loaded': 0}
    with REPORT.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('checks', 'source_sha256')}))


if __name__ == '__main__':
    main()
