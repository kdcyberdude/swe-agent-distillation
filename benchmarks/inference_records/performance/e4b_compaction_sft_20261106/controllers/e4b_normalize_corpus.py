import hashlib
import json
from pathlib import Path
import sys

root = Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
sys.path.insert(0,str(root/'benchmarks/sft_data'))
from adk_distillation import native_task_text
state = Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
source, output = state/'corpus-v3',state/'corpus-v4'
output.mkdir(exist_ok=False)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
report = json.loads((source/'report.json').read_text())
for split in ('train','validation'):
    with (source/(split+'.jsonl')).open() as incoming, (output/(split+'.jsonl')).open('w') as outgoing:
        for line in incoming:
            row = json.loads(line)
            raw = row['source']['task_text']
            text = native_task_text(raw)
            assert row['messages'][1]['content'] == text+'\n\nRepository workspace: /workspace.'
            row['source'].update(task_text=text,raw_task_text_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                                 task_text_normalization='issue-envelope-v1')
            outgoing.write(json.dumps(row,ensure_ascii=False)+'\n')
    report['splits'][split]['sha256'] = sha(output/(split+'.jsonl'))
report['normalization_stage'] = dict(source=str(source), source_report_sha256=sha(source/'report.json'),
    script_sha256=sha(Path(__file__)), converter_sha256=sha(root/'benchmarks/sft_data/adk_distillation.py'),
    policy='Source task metadata is issue-only. Model-visible messages,selection and splits are unchanged.')
(output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('selected','admission','splits')}))
