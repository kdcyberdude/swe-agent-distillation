"""Private M2 warmup protocol successor; all external/native math retained."""
import ast,hashlib
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-native-M2-import-order-recovery-resume-20261011-runtime-v1.py')
_raw=_prior.read_bytes()
if len(_raw)!=19305 or hashlib.sha256(_raw).hexdigest()!='c9ca9b77c9a24d3d60d1260692d3b9473e2c7e66698e5f79a023ad1bd203b39f':raise ValueError('Frozen native M2 import-order runtime')
_tree=ast.parse(_raw);_entry=_tree.body.pop()
if not(isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'"):raise ValueError('Exact prior final entry')
exec(compile(_tree,str(_physical),'exec'),globals())
P='grpo31-native-M2-warmup-recovery-resume-20261011-'
CANDIDATE=HERE/(P+'candidate-v1.py');CANDIDATE_SHA='cc6cf97b99f350addace10b0a3e43177c035f1ba3db8e410666e59950eb7ed66'
_original_core=core;_original_sampler_source=sampler_source;_original_install=install_native_helpers

def warmup_candidate():return load(CANDIDATE,CANDIDATE_SHA)
def resident_source(raw):
    original,prior=_original_core().resident_source(raw)
    return original,warmup_candidate().resident_source(prior)
def core():
    module=_original_core();module.resident_source=resident_source;return module
def sampler_source(raw):
    original,prior=_original_sampler_source(raw)
    return original,warmup_candidate().sampler_source(prior)
def helper_provenance():
    c=core();candidate=warmup_candidate();_,warmup=candidate.warmup_source(frozen(candidate.WARMUP,candidate.WARMUP_SHA))
    _,resident=c.resident_source(frozen(c.RESIDENT,c.RESIDENT_SHA));_,tap=sampler_source(frozen(TAP,TAP_SHA))
    return dict(resident_original_source_sha256=c.RESIDENT_SHA,resident_compiled_source_sha256=digest(resident.encode()),sampler_original_source_sha256=TAP_SHA,sampler_compiled_source_sha256=digest(tap.encode()),warmup_original_source_sha256=candidate.WARMUP_SHA,warmup_compiled_source_sha256=digest(warmup.encode()),native_math_statements_inverse_verified=True,single_M1_observer=False,observation_scope='Existing native sampler metadata and exact source-derived native M2 warmup IDs/batches/finish drain; no gain attribution')
def install_native_helpers(assembly):
    names=('vllm30_v2_natural4_warmup_v1','vllm30_v2_resident_hook_v5','vllm30_v2_capture_tap_v2')
    require(not any(name in sys.modules for name in names),'Native M2 helper must install before native import/capture')
    candidate=warmup_candidate();_,changed=candidate.warmup_source(frozen(candidate.WARMUP,candidate.WARMUP_SHA))
    module=ModuleType(names[0]);module.__file__=str(candidate.WARMUP);sys.modules[names[0]]=module
    try:
        exec(compile(changed,str(candidate.WARMUP)+':private_native_M2_warmup','exec'),vars(module))
        _original_install(assembly)
    except BaseException:
        sys.modules.pop(names[0],None);raise
if __name__=='__main__':print('DEFAULT_OFF_NATIVE_M2_WARMUP_ROOT_AUTHORITY_REQUIRED')
