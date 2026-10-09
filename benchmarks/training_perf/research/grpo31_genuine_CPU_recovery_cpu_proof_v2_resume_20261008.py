"""Complete fake held-manifest archive gate; original38 semantic checks retained."""
import ast
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
PRIOR=HERE/'grpo31_genuine_CPU_recovery_cpu_proof_resume_20261008.py'
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='57a722c3eef9473406866fd6fae8f17f4fcab21aa4333bb9057a98cc2ceb0709':
    raise ValueError('Original synthetic recovery proof changed')
_tree=ast.parse(PRIOR.read_text());SEAMS=dict(reader=0,held_manifest=0,flag_negatives=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='grpo31_genuine_CPU_recovery_resume_20261008':alias.name='grpo31_genuine_CPU_recovery_v2_resume_20261008';SEAMS['reader']+=1
    if isinstance(node,ast.Call) and ast.unparse(node.func)=='job.update':
        require_keywords={k.arg for k in node.keywords}
        if require_keywords=={'default_off','dispatch_admitted','dispatch_allowed'}:
            for kw in node.keywords:
                if kw.arg=='default_off':kw.value.value=True
                if kw.arg=='dispatch_admitted':kw.value.value=False
            SEAMS['held_manifest']+=1
    if isinstance(node,ast.FunctionDef) and node.name=='main':
        for index,statement in enumerate(node.body):
            if isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call) and statement.value.args and isinstance(statement.value.args[0],ast.Constant) and statement.value.args[0].value=='full_synthetic_failed_receipt_archive_launch_source_contract_PASS':
                node.body[index+1:index+1]=ast.parse("for flag,value in [('default_off',False),('dispatch_admitted',True),('dispatch_allowed',False)]:\n    prior=job[flag];job[flag]=value\n    rejects('held_manifest_reject_'+flag,lambda:archive_ns['archive_gate'](spec))\n    job[flag]=prior").body;SEAMS['flag_negatives']+=1;break
if any(count!=1 for count in SEAMS.values()):raise ValueError('Exact synthetic held-manifest proof deltas changed')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
