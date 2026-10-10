"""Private readiness owner-schema correction; original request/native math unchanged."""
import ast
import hashlib
from pathlib import Path

PRIOR=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/grpo31-original-M1-compiler-ready-recovery-resume-20261011-runtime-v1.py')
raw=PRIOR.read_bytes()
if len(raw)!=3735 or hashlib.sha256(raw).hexdigest()!='9aa0edcbefe0ef27fcbbc05fb1327c9b8a9f5e2f678322a63725d640ba53c03d':raise ValueError('Frozen compiler/readiness runtime')
original=raw.decode()
before="expected={key:owner[key] for key in ('pid','start_ticks','boot_id','invocation_id','cgroup')}"
after="expected={key:owner[key] for key in ('unit','main_pid','main_start_ticks','invocation_id','control_group')}"
if original.count(before)!=1:raise ValueError('One exact owner record identity seam')
compiled=original.replace(before,after)
if compiled.replace(after,before)!=original:raise ValueError('Whole runtime inverse except actual original owner fields')
tree=ast.parse(compiled);entry=tree.body.pop()
if not (isinstance(entry,ast.If) and ast.unparse(entry.test)=="__name__ == '__main__'"):raise ValueError('Original final runtime entry')
exec(compile(tree,str(PRIOR)+':original_owner_record_schema','exec'),globals())
_owner_original_source=original;_owner_compiled_source=compiled

if __name__=='__main__':print('DEFAULT_OFF: exact original owned-unit schema; fresh runtime/root authority required')
