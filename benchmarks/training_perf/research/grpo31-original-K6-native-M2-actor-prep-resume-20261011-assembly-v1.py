"""Private native M2 actor assembly; no M1 capture or authority issuance."""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-private-startup-entry-recovery-resume-20261011-assembly-v1.py')
_raw=_prior.read_bytes()
if len(_raw)!=2036 or hashlib.sha256(_raw).hexdigest()!='f3c3674706f0a3bc047bf1fc319652bb409560fe07b3e58630f8292e39bf52b6':raise ValueError('Frozen entry-corrected native assembly')
_tree=ast.parse(_raw);_entry=_tree.body.pop()
if not(isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'"):raise ValueError('Exact final entry')
exec(compile(_tree,str(_physical),'exec'),globals())
PREFIX='grpo31-original-K6-native-M2-actor-prep-resume-20261011-'
PREPARATION=HERE/(PREFIX+'preparation-v1.json');WORKER=HERE/(PREFIX+'worker-v1.py');SITE=HERE/(PREFIX+'site-v1.py')
_native_diagnostic=diagnostic;_native_build=build;_native_gate=manifest_gate;_native_activation=private_activate;_native_worker_tree=worker_tree;_native_admission=admission

def runtime():
    ref=json.loads(PREPARATION.read_bytes())['packet']['runtime-v1.py'];path=HERE/(PREFIX+'runtime-v1.py')
    require(ref['path']==str(path),'Exact private M2 runtime path')
    raw=path.read_bytes();require(len(raw)==ref['bytes'] and sha(raw)==ref['sha256'],'Exact private M2 runtime bytes')
    module=ModuleType('_grpo31_private_native_M2_runtime');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(module));return module

def diagnostic(packet):
    module=_native_diagnostic(packet)
    raw=source(DIAGNOSTIC).decode();fn=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='preflight')
    original=ast.get_source_segment(raw,fn)
    before="req['host_ram_peak_gib_estimate'] == 64 and req['cpu_threads'] == 8"
    after="req['host_ram_peak_gib_estimate'] == 49 and req['cpu_threads'] == 2"
    oldtime="(4500 if role == 'actor' else 900)";newtime="(180 if role == 'actor' else 900)"
    require(original.count(before)==original.count(oldtime)==1,'Exact native diagnostic resource seams')
    changed=original.replace(before,after).replace(oldtime,newtime)
    require(changed.replace(after,before).replace(newtime,oldtime)==original,'Whole original preflight inverse except bounded M2 resources')
    exec(compile(changed,str(DIAGNOSTIC)+':private_M2_resources','exec'),vars(module))
    original_recipe=module.recipe;core=runtime().core()
    module.recipe=lambda role,identity,port:core.actor_argv(identity,port) if role=='actor' else original_recipe(role,identity,port)
    module._M2_original_preflight=original;module._M2_compiled_preflight=changed
    return module

def admission(spec):
    plan,prep=_native_admission(spec)
    require(plan['native_M2']==dict(original_K6_indices=[0,1],seeds=[2026092900,2026092901],max_num_seqs=2,KV_pool_bytes=4831838208,max_model_len=32768,single_M1_observer_disabled=True),'Separate fresh root M2 startup authority')
    return plan,prep

def manifest_gate(path,runtime=False):
    manifest,d=_native_gate(path,runtime=runtime)
    globals()['runtime']().admission(_view(),manifest)
    return manifest,d

def _view():return type('M2AssemblyView',(),dict(record=staticmethod(record),manifest_gate=staticmethod(manifest_gate),ENV=ENV))

def build(startup_ref,runtime_ref=None):
    require(runtime_ref is not None,'Separate fresh root M2 request/runtime authority')
    manifest=_native_build(startup_ref)
    manifest['resource_request'].update(cpu_threads=2,host_ram_peak_gib_estimate=49,timeout_seconds=180)
    manifest['native_M2_root_binding']=dict(single_M1_observer_disabled=True,original_K6_indices=[0,1],policy_version='base')
    manifest['original_native_M2']=dict(schema='grpo31_original_K6_native_M2_extension_v1',admission=runtime_ref)
    runtime().admission(_view(),manifest)
    return manifest

def private_activate():
    # Coherent native module names/globals; original files/pins remain unchanged.
    runtime().install_native_helpers(_view())
    _native_activation()

def provenance(name):
    if name!=TARGET:return None
    r=route()
    return dict(original_staged_runner_sha256=r.RUNNER_SHA,companion_route_sha256=PINS[str(ROUTE)],compiled_AST_sha256=sha(ast.dump(r.private_runner_tree(),include_attributes=False).encode()),native_runner_inverse_verified=True,transformation='Original post-model startup metadata only; no single-M1 observer',native_M2_helpers=runtime().helper_provenance())

def worker_tree():
    tree=_native_worker_tree();original=copy.deepcopy(tree);count=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Tuple) and all(isinstance(n,ast.Constant) for n in node.elts) and ast.literal_eval(node)==('imports','capture','resident','cache','startup'):
            node.elts.append(ast.Constant('native-M2'));count+=1
    inverse=copy.deepcopy(tree)
    for node in ast.walk(inverse):
        if isinstance(node,ast.Tuple) and node.elts and isinstance(node.elts[-1],ast.Constant) and node.elts[-1].value=='native-M2':node.elts.pop()
    require(count==1 and ast.dump(inverse)==ast.dump(original),'Whole native worker inverse except private M2 metadata directory')
    return ast.fix_missing_locations(tree)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true');parser.add_argument('--admission');parser.add_argument('--runtime-admission');args=parser.parse_args()
    if not args.build:
        require(not args.admission and not args.runtime_admission,'Default off without authority');print('DEFAULT_OFF_PRIVATE_NATIVE_M2_ASSEMBLY');return
    require(args.admission and args.runtime_admission,'Two fresh root authority files')
    def ref(value):
        path=Path(value);require(path.resolve()==path and path.is_absolute() and not path.is_symlink() and 0<path.stat().st_size<=65536,'Canonical authority64KiB before read')
        raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=sha(raw))
    print(json.dumps(build(ref(args.admission),ref(args.runtime_admission)),indent=2))

if __name__=='__main__':main()
