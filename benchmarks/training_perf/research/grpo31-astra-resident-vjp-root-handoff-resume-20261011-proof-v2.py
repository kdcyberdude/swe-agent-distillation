"""Real CPU temporary-tree regression for an absent queue worker directory."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
P = 'grpo31-astra-resident-vjp-root-handoff-resume-20261011-'
PATH = HERE/(P+'controller-v2.py')
spec = importlib.util.spec_from_file_location('_controller_v2_proof', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def rejected(call):
    try:
        call()
    except (ValueError, FileExistsError):
        return
    raise AssertionError('Invalid output creation accepted')


old = ast.parse((HERE/(P+'controller-v1.py')).read_text())
new = ast.parse(PATH.read_text())
old_functions = {node.name:ast.dump(node) for node in old.body if isinstance(node,ast.FunctionDef)}
new_functions = {node.name:ast.dump(node) for node in new.body if isinstance(node,ast.FunctionDef)}
for name in old_functions.keys()-{'validate','run'}:
    assert old_functions[name] == new_functions[name], name
assert set(new_functions)-set(old_functions) == {'create_output'}
negative = 0
with tempfile.TemporaryDirectory(prefix=P+'CPU-tree-') as directory:
    job = Path(directory)/'job';job.mkdir()
    output = job/'worker'/'resident-vjp'
    ap = {'queue_job_directory':str(job),'output_directory':str(output)}
    assert not output.parent.exists()
    module.create_output(ap,output)
    assert output.is_dir() and (output.stat().st_mode&0o777)==0o700
    assert output.parent.is_dir() and (output.parent.stat().st_mode&0o777)==0o700
    rejected(lambda:module.create_output(ap,output));negative+=1
    other = Path(directory)/'other';other.mkdir()
    rejected(lambda:module.create_output(ap,other/'worker'/'resident-vjp'));negative+=1
    job2=Path(directory)/'job2';job2.mkdir()
    (job2/'worker').symlink_to(other,target_is_directory=True)
    output2=job2/'worker'/'resident-vjp'
    rejected(lambda:module.create_output({'queue_job_directory':str(job2),'output_directory':str(output2)},output2));negative+=1
    job3=Path(directory)/'job3';job3.mkdir();(job3/'worker').mkdir()
    output3=job3/'worker'/'resident-vjp'
    module.create_output({'queue_job_directory':str(job3),'output_directory':str(output3)},output3)
    assert output3.is_dir()
    missing=Path(directory)/'not-a-job'
    rejected(lambda:module.create_output({'queue_job_directory':str(missing),'output_directory':str(missing/'worker'/'resident-vjp')},missing/'worker'/'resident-vjp'));negative+=1

default=subprocess.run(['uv','run','--no-project','--offline',str(PATH)],capture_output=True,text=True,timeout=20)
assert default.returncode==0 and 'DEFAULT_OFF' in default.stdout
report=dict(schema='grpo31_resident_vjp_queue_output_parent_CPU_proof_v2',passed=True,
    absent_parent_real_temporary_tree_passed=True,existing_parent_passed=True,negative_cases=negative,
    unchanged_owner_identity_permit_cleanup_function_AST=True,physical_default_off=True,
    source_sha256=hashlib.sha256(PATH.read_bytes()).hexdigest(),actual_AP_or_permit_issued=False,
    framework_GPU_queue_lease_calls=0,actual_GPU_semantics_qualified=False)
module.write(HERE/(P+'proof-v2.json'),report)
print(json.dumps(report))
