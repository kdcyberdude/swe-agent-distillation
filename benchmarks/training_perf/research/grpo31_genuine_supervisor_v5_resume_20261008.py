"""Original lifetime envelopes; inspection failures cannot escape fallback drain."""
import ast
import copy
import hashlib
from pathlib import Path
import resource

import grpo31_genuine_supervisor_v4_resume_20261008 as prior
PRIOR=Path(prior.__file__)
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='829bcb7767cc246b3645d2bfbcbf737aacbf02165aee5cb089f78e943f40a4c9':
    raise ValueError('Frozen bounded numeric supervisor changed')


def inspection_safe_drain(p,manifest,deadline):
    observed=None;closed=False;errors=[];error_count=0;attempts=0
    while time.monotonic()<deadline:
        attempts+=1
        try:
            ops=p.Ops();original_run=ops.run
            def bounded_run(command,*,timeout):
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Original drain inspection deadline elapsed')
                return original_run(command,timeout=min(timeout,remaining))
            ops.run=bounded_run
            observed=ops.show(manifest['unit']);group=observed.get('ControlGroup','')
            closed=({'ActiveState','MainPID','ControlGroup'}<=set(observed)
                and observed.get('ActiveState') in ('inactive','failed') and observed.get('MainPID')=='0'
                and (not group or not ops.cgroup_pids(group)))
            if closed:break
        except Exception as error:
            # The controller's installed SIGTERM/SIGINT handler uses this exact marker.
            if isinstance(error,RuntimeError) and str(error).startswith('Controller interrupted: '):raise
            error_count+=1
            if len(errors)<32:errors.append(dict(type=type(error).__name__,message=str(error)[-400:],at_monotonic=time.monotonic()))
            closed=False
        remaining=deadline-time.monotonic()
        if remaining>0:time.sleep(min(.2,remaining))
    return dict(observed=observed,terminal_observed=closed,no_unverified_signal=True,
        queue_leases_retained_through_wait=True,admission=False,deadline=deadline,
        inspection_attempts=attempts,inspection_error_count=error_count,inspection_errors=errors,
        inspection_errors_truncated=error_count>len(errors),actual_return_monotonic=time.monotonic())


_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={'grpo31-genuine-episode-resume-20261008-preparation-v4.json':'grpo31-genuine-episode-resume-20261008-preparation-v5.json',
    'grpo31-genuine-episode-resume-20261008-admitted-plan-v5.json':'grpo31-genuine-episode-resume-20261008-admitted-plan-v6.json'}
SEAMS={value:0 for value in REPLACEMENTS};SEAMS['drain']=0
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
for index,node in enumerate(_tree.body):
    if isinstance(node,ast.FunctionDef) and node.name=='no_signal_drain':
        replacement=ast.parse("def no_signal_drain(p,manifest,deadline): return inspection_safe_drain(p,manifest,deadline)").body[0]
        _tree.body[index]=replacement;SEAMS['drain']+=1
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact inspection-safe drain/source routes differ')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
