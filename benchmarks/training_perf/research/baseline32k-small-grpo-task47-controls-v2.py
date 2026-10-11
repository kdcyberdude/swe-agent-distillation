"""Held controls: retain earned reset; allow native pytest120s within total240s."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'baseline32k-small-grpo-task47-controls-v1.py'
SOURCE_SHA='b9eb94a2ed91da8b780f87c843c72f26a8ce7bb9af9500c6ab2c204ad35b1edd'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Immutable actual first control source')
spec=importlib.util.spec_from_file_location('_task47_original_controls',SOURCE)
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
PREP=HERE/'baseline32k-small-grpo-task47-continuation-readiness-PREP-v2.json'
BOUNDS=dict(old.BOUNDS,pytest_command_seconds=120)
scope=dict(vars(old),PREP=PREP,BOUNDS=BOUNDS,__file__=__file__)


def routed(original,before,after):
    code=original.__code__
    old.require(code.co_consts.count(before)==1,'One literal metadata route')
    return FunctionType(code.replace(co_consts=tuple(after if v==before else v for v in code.co_consts)),
        scope,original.__name__,original.__defaults__,original.__closure__)


gate=routed(old.gate,'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-SFT600-original-query600-v1/receipt.json',
    'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT600-original-query600-v2/receipt.json')
controls=routed(old.controls,'baseline32k-small-grpo-task47-controls-v1','baseline32k-small-grpo-task47-controls-v2')
scope.update(gate=gate,controls=controls)
source=inspect.getsource(old.work)
reset_start=source.index("        snapshot=Path(plan['canonical_selection']['snapshot']['path']);snapshot_sha=sha(snapshot)")
reset_end=source.index("        os.environ['GRPO_LAB_BOUNDED_DOCKER']='1'")
reset_old=source[reset_start:reset_end]
reset_new='''        earned=plan['earned_reset']
        require(sha(earned['path'])==earned['sha256'],'Unchanged actual first clean/published reset proof')
        reset=read(earned['path'])
        require(reset['base_commit']==task['base_commit'] and reset['clean']
            and reset['snapshot_tree']==reset['published_tree']
            and reset['snapshot_sha256']==plan['earned_snapshot_sha256'], 'Actual same immutable clean snapshot')
        write(output/'reset-reuse.json',dict(evidence=earned,reset=reset,
            published_tree_requeried=False,extra_snapshot_reset=False))
        report['reset']=reset
'''
before="        result=original_command(command,cwd=cwd,timeout=min(timeout or 45,45,max(1,deadline-time.monotonic())))"
after="""        pytest=command[:2]==['docker','exec'] and 'python' in command and command[command.index('python')+1:command.index('python')+3]==['-m','pytest']
        limit=120 if pytest else45
        try:
            result=original_command(command,cwd=cwd,timeout=min(timeout or limit,limit,max(1,deadline-time.monotonic())))
        except subprocess.TimeoutExpired as error:
            for name,value in (('stdout',error.stdout),('stderr',error.stderr)):
                text=value.decode('utf-8',errors='replace') if isinstance(value,bytes) else value or ''
                (output/('timed-out-command.'+name+'.txt')).write_text(text[:2**20])
            write(output/'timed-out-command.json',dict(command=command,timeout_seconds=error.timeout,
                native_return_code=None,original_verification_result_earned=False,pytest=pytest))
            raise""".replace('else45','else 45')
EDITS=[(before,after),(reset_old,reset_new)]
changed=source
for before,after in EDITS:
    old.require(changed.count(before)==1,'One bounded functional control seam');changed=changed.replace(before,after,1)
inverse=changed
for before,after in reversed(EDITS):
    old.require(inverse.count(after)==1,'One functional inverse seam');inverse=inverse.replace(after,before,1)
old.require(inverse==source,'Original verifier/resources/cleanup outside exact cap+earned-reset changes')
exec(compile(ast.parse(changed),str(SOURCE)+':task47 controls2', 'exec'),scope)
work=scope['work'];work.source_inverse_verified=True
controls.source_route_only=True


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--controls',action='store_true');mode.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--after-receipt');parser.add_argument('--after-receipt-sha256')
    args=parser.parse_args()
    if not args.controls and not args.worker:print('{"default_off":true,"GPU_Docker_framework_network_calls":0}')
    else:
        old.require(args.output is not None and args.after_receipt and args.after_receipt_sha256,
            'Owned outputs and actual newly closed small SFT prerequisite')
        (controls if args.controls else work)(args)
