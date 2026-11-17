import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

root = Path('/audit/e4b-summary-full-v11')
tokenizer = AutoTokenizer.from_pretrained('/student', local_files_only=True)


def stats(values):
    values = sorted(values)
    if not values:
        return {'count': 0}
    return dict(count=len(values), total=sum(values), mean=round(sum(values)/len(values), 1),
                p50=values[math.ceil(len(values)*.5)-1],
                p95=values[math.ceil(len(values)*.95)-1],
                p99=values[math.ceil(len(values)*.99)-1], maximum=values[-1])


def add_usage(metrics, usage):
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        if usage.get(key) is not None:
            metrics['generation_'+key].append(usage[key])
    details = usage.get('completion_tokens_details') or {}
    reasoning = details.get('reasoning_tokens')
    if reasoning is not None:
        metrics['generation_reasoning_tokens'].append(reasoning)
        metrics['generation_nonreasoning_tokens'].append(usage['completion_tokens']-reasoning)


def cohort(directories):
    metrics, counts, methods = defaultdict(list), Counter(), Counter()
    manifest = []
    # Freeze the list before reading any episode, and never open incomplete episodes.
    receipts = [(p, p.read_bytes()) for d in directories for p in sorted(d.glob('*.json'))]
    for p, raw in receipts:
        receipt = json.loads(raw)
        counts['episode_status_'+receipt['status']] += 1
        if receipt['status'] != 'complete':
            continue
        data = p.with_suffix('.jsonl.gz')
        assert data.is_file(), str(data)
        manifest.append(dict(receipt=str(p.relative_to(root)),
                             receipt_sha256=hashlib.sha256(raw).hexdigest(),
                             data_bytes=data.stat().st_size))
        pending_first_actor = False
        with gzip.open(data, 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                assert row['serialization_version'] == 'adk-compaction-native-v4'
                assert len(row['input_ids']) == row['token_count'] <= 32768
                assert row['target_tokens'] == row['token_count']-row['loss_start']
                counts[row['kind']+'_windows'] += 1
                if row['kind'] == 'summary':
                    methods[row['summary_target_method']] += 1
                    content = row['target']['content']
                    metrics['retained_summary_content_tokens'].append(
                        len(tokenizer(content, add_special_tokens=False)['input_ids']))
                    metrics['serialized_summary_target_tokens'].append(row['target_tokens'])
                    metrics['native_summary_input_prefix_tokens'].append(row['loss_start'])
                    metrics['summary_training_window_tokens'].append(row['token_count'])
                    if row.get('teacher_usage'):
                        add_usage(metrics, row['teacher_usage'])
                    pending_first_actor = True
                else:
                    assert row['actor_context']['original_task_retained']
                    metrics['all_saved_actor_input_tokens'].append(row['loss_start'])
                    if row['summary_number']:
                        assert row['actor_context']['latest_summary_retained']
                        metrics['all_postcompaction_actor_input_tokens'].append(row['loss_start'])
                    if pending_first_actor:
                        metrics['first_actor_input_after_compaction_tokens'].append(row['loss_start'])
                        pending_first_actor = False
    return dict(counts=dict(counts), summary_methods=dict(methods),
                metrics={key:stats(value) for key,value in sorted(metrics.items())},
                completed_episode_manifest=manifest)


started = datetime.now(timezone.utc).isoformat()
screen = cohort([root/'screen/train', root/'screen/validation'])
full = cohort(sorted((root/'replay').glob('shard-*/*')))

# The reviewed screen is closed; its log includes rejected attempts omitted from
# accepted training rows. The live full-replay log is intentionally not read.
provider_path = root/'screen/provider_calls.jsonl'
if not provider_path.exists():
    provider_path = provider_path.with_suffix('.jsonl.gz')
opener = gzip.open if provider_path.suffix == '.gz' else open
provider_metrics, provider_counts = defaultdict(list), Counter()
with opener(provider_path, 'rt') as stream:
    for line in stream:
        record = json.loads(line)
        provider_counts[record['type']] += 1
        if record['type'] == 'finish' and record.get('status') == 200:
            add_usage(provider_metrics, record['response']['usage'])

report = dict(
    audit_version=1, started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
    tokenizer='/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct',
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    source_root='/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106/e4b-summary-full-v11',
    serialization_version='adk-compaction-native-v4',
    percentile_method='nearest rank; integer token counts',
    screen=screen, completed_full_replay_snapshot=full,
    screen_provider_all_attempts=dict(counts=dict(provider_counts),
        metrics={key:stats(value) for key,value in sorted(provider_metrics.items())}),
    interpretation=[
        'Retained summary content excludes chat wrappers; serialized target includes target formatting.',
        'Native summary prefix is the selected text ADK gives the summarizer, not the full preceding actor context; older tool payloads are omitted.',
        'Generation usage includes offline teacher guidance and reasoning. Full-replay generation statistics include accepted summary calls only; screen provider totals include rejected attempts.',
        'First actor input after compaction includes instructions, original task/hints, tools, latest summary and recent retained events. Only saved windows are counted.',
        'Full replay is a time-bounded snapshot of complete episodes, not final corpus totals or a maximum-size guarantee.',
        'Public trigger 14336 tokens, interval15, overlap2, retained events5; model context32768 shared by input, reasoning and output.',
    ])
print(json.dumps(report, indent=2))
