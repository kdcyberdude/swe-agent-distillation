"""Actual shared-KV M2 startup successor with original source/model gates."""
import ast,hashlib
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-native-M2-cache-metadata-recovery-resume-20261011-assembly-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='fdc3c49c359212b8db13b177556b0b798360002976ed69f44f0756e0bd151dcb':raise ValueError('Frozen shared-KV assembly')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
PREFIX='baseline32k-vllm-batch-'
PREPARATION=HERE/(PREFIX+'preparation-v2.json');WORKER=HERE/(PREFIX+'worker-v2.py');SITE=HERE/(PREFIX+'site-v2.py')
_profile_old_export=export_startup;_profile_old_diagnostic=diagnostic;_profile_old_build=build

def diagnostic(packet):
    module=_profile_old_diagnostic(packet)
    original=module._M2_compiled_preflight
    before="(180 if role == 'actor' else 900)";after="(240 if role == 'actor' else 900)"
    require(original.count(before)==1,'One separately bounded140s actor preflight')
    changed=original.replace(before,after)
    require(changed.replace(after,before)==original,'Exact diagnostic timeout inverse')
    exec(compile(changed,str(DIAGNOSTIC)+':profile140s','exec'),vars(module))
    return module

def build(startup_ref,runtime_ref=None):
    manifest=_profile_old_build(startup_ref,runtime_ref)
    manifest['resource_request'].update(timeout_seconds=240,disk_free_min_gib=8,disk_output_quota_gib=1)
    return manifest

def export_startup(runner):
    result=_profile_old_export(runner)
    if result is not None:runtime().attach_profile(runner)
    return result


# Inherited M2 factories use packet aliases; only the new immutable file route changes.
_runtime_route_raw = _physical.with_name('grpo31-original-K6-native-M2-actor-prep-resume-20261011-assembly-v1.py').read_bytes()
require(hashlib.sha256(_runtime_route_raw).hexdigest()=='4f40e4f982c560a99aafc1ae20778080db5c7b66ee92e8d407efbe3af6616c92','Exact original M2 runtime provider source')
_runtime_route_source = _runtime_route_raw.decode()
_runtime_route_fn = next(n for n in ast.parse(_runtime_route_source).body if isinstance(n,ast.FunctionDef) and n.name=='runtime')
_runtime_route_old = ast.get_source_segment(_runtime_route_source,_runtime_route_fn)
_runtime_route_new = _runtime_route_old.replace("PREFIX+'runtime-v1.py'", "PREFIX+'runtime-v2.py'")
require(_runtime_route_new.replace("PREFIX+'runtime-v2.py'", "PREFIX+'runtime-v1.py'")==_runtime_route_old, 'Exact M2 runtime-route inverse')
exec(compile(_runtime_route_new,str(_physical)+':v2_runtime_route','exec'),globals())

if __name__=='__main__':main()
