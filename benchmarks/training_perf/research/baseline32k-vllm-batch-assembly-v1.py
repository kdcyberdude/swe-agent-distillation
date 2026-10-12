"""Actual shared-KV M2 startup successor with original source/model gates."""
import ast,hashlib
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-native-M2-cache-metadata-recovery-resume-20261011-assembly-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='fdc3c49c359212b8db13b177556b0b798360002976ed69f44f0756e0bd151dcb':raise ValueError('Frozen shared-KV assembly')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
PREFIX='baseline32k-vllm-batch-'
PREPARATION=HERE/(PREFIX+'preparation-v1.json');WORKER=HERE/(PREFIX+'worker-v1.py');SITE=HERE/(PREFIX+'site-v1.py')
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

if __name__=='__main__':main()
