"""Pure source transform for a reviewed next-epoch v5 worker; exact inverse retained."""
import ast
import copy
import json
from pathlib import Path


def routed_worker(original):
    node=copy.deepcopy(original)
    changes=[]
    env_calls=[n for n in ast.walk(node) if isinstance(n,ast.Call) and ast.unparse(n.func)=='env.update']
    if len(env_calls)!=1:raise ValueError('One preserved original worker env.update')
    call=env_calls[0]
    keyword=ast.keyword(arg='GRPO31_V5_NATIVE_TRACE_ADMISSION',value=ast.parse(
        "str(out/'native-trace-runtime-admission-v1.json') if m['diagnostic_role']=='actor' else ''",mode='eval').body)
    call.keywords.append(keyword)
    matches=[(i,n) for i,n in enumerate(node.body) if isinstance(n,ast.Expr)
             and ast.unparse(n)=="os.execvpe(m['actor_argv'][0], m['actor_argv'], env)"]
    if len(matches)!=1:raise ValueError('One original native exec argv seam')
    index,old=matches[0]
    added=ast.parse("_native_trace_argv = trace_profile_argv(m, out) if m['diagnostic_role']=='actor' else m['actor_argv']").body[0]
    replacement=ast.parse('os.execvpe(_native_trace_argv[0], _native_trace_argv, env)').body[0]
    node.body[index:index+1]=[added,replacement]
    inverse=copy.deepcopy(node)
    restored_call=next(n for n in ast.walk(inverse) if isinstance(n,ast.Call) and ast.unparse(n.func)=='env.update')
    restored_call.keywords=[k for k in restored_call.keywords if k.arg!='GRPO31_V5_NATIVE_TRACE_ADMISSION']
    inverse.body[index:index+2]=[copy.deepcopy(old)]
    if ast.dump(inverse,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Complete original v5 worker inverse failed')
    return ast.fix_missing_locations(node),dict(added_trace_environment=1,native_argv_prefix=1,
        full_worker_inverse=True,unchanged_original_actor_argv=True,unchanged_SUMMARY_argv=True)


def trace_profile_argv(manifest, out):
    from grpo31_v5_native_trace_controller_resume_20261009_v2 import profile_argv
    path=Path(out)/'native-trace-runtime-admission-v1.json'
    return profile_argv(manifest['actor_argv'],json.loads(path.read_text()))
