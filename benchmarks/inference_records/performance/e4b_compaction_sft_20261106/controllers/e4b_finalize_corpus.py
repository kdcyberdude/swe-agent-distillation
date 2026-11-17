from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

root = Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
sys.path.insert(0,str(root/'benchmarks/sft_data'))
from adk_distillation import finalize_submission
state = Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
source,output = state/'corpus-v4',state/'corpus-v5'
output.mkdir(exist_ok=False)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
report = json.loads((source/'report.json').read_text())
rejected = Counter()
for split in ('train','validation'):
    selected = []
    with (source/(split+'.jsonl')).open() as incoming, (output/(split+'.jsonl')).open('w') as outgoing:
        for line in incoming:
            try:
                row = finalize_submission(json.loads(line))
            except ValueError as error:
                rejected[str(error)] += 1
                continue
            outgoing.write(json.dumps(row,ensure_ascii=False)+'\n')
            selected.append(row)
    report['splits'][split].update(tasks=len(selected),sha256=sha(output/(split+'.jsonl')),
        teachers=Counter(r['source']['teacher'] for r in selected),
        families=Counter(r['axes']['family'] for r in selected),
        cleanup_actions=sum('submission_cleanup_action_index' in r['source'] for r in selected))
    report['admission'][split+'_rows'] = len(selected)
report['selected'] = sum(r['tasks'] for r in report['splits'].values())
report['native_submission_stage'] = dict(source=str(source),source_report_sha256=sha(source/'report.json'),
    script_sha256=sha(Path(__file__)),converter_sha256=sha(root/'benchmarks/sft_data/adk_distillation.py'),
    rejected=rejected,policy='Clean the source patch.txt artifact before native automatic git capture; preserve historical stdout and exit status. No events are removed.')
(output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('selected','admission','splits','native_submission_stage')}))
