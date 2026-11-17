import ast
import json
from pathlib import Path

state=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
path=state/'batch-pass-controller-v2.py'
tree=ast.parse(path.read_text())
assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign)
    and any(isinstance(t,ast.Name) and t.id=='valid' for t in n.targets))
predicate=compile(ast.Expression(assignment.value),str(path),'eval')
baseline=dict(returncode=0,status='bounded_stop',source_sha256='expected',steps=100,
              validation_final=dict(nll=.5))
cases={'valid':({}, {},True),'failed_exit':({'returncode':1},{},False),
    'failed_manifest':({'status':'failed'},{},False),
    'wrong_source':({'source_sha256':'other'},{},False),
    'wrong_resume':({},dict(resumed_from='other'),False),
    'no_continuation':({'steps':32},{},False),
    'missing_validation':({'validation_final':None},{},False)}
results={}
for name,(changes,manifest_changes,expected) in cases.items():
    actual=bool(eval(predicate,{},dict(sustained=baseline|changes,
        manifest=dict(resumed_from='checkpoint')|manifest_changes,winner=dict(checkpoint='checkpoint'),
        status=dict(source_sha256={'e4b_compaction_lora.py':'expected'}))))
    assert actual is expected,(name,actual)
    results[name]=dict(accepted=actual,expected=expected)
(state/'sustained-admission-regression-v2.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
