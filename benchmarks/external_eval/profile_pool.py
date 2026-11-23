"""Step 1: profile the 110-task training pool. Writes counts only (no patch text).

uv run --no-project python benchmarks/external_eval/profile_pool.py \
  --tasks data/tasks.jsonl --ids /alex/gemma_swe_artifacts/training_env_20261123/pool_ids.json \
  --out /alex/gemma_swe_artifacts/external_eval_20261123/profile.json
"""
import argparse
import json
from pathlib import Path

from metrics import summarize, task_metrics

parser = argparse.ArgumentParser()
parser.add_argument('--tasks', type=Path, required=True)
parser.add_argument('--ids', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()

ids = set(json.loads(args.ids.read_text()))
rows = [task_metrics(json.loads(line)) for line in args.tasks.open() if json.loads(line)['instance_id'] in ids]
assert len(rows) == len(ids), (len(rows), len(ids))
profile = dict(source=dict(tasks=str(args.tasks), ids=str(args.ids)),
               definitions=dict(
                   statement_words='whitespace-split words of problem_statement; thin = <=25',
                   kind='rule-based from PR title (gitmoji, keywords) then body; see metrics.task_kind',
                   patch_lines='added+removed lines of the reference code patch (task.patch)',
                   patch_files='files touched by the reference code patch',
                   required_tests="test functions the grader requires (added/modified defs in test_patch, grader's rule)"),
               summary=summarize(rows), per_task=rows)
args.out.write_text(json.dumps(profile, indent=1) + '\n')
print(json.dumps(profile['summary'], indent=1))
