"""Default-off private original serving assembly with diagnostic M1 capture."""
import ast
import copy
import hashlib
from pathlib import Path
from types import ModuleType

_physical = Path(__file__).resolve()
_entry = _physical.with_name('grpo31-private-startup-entry-recovery-resume-20261011-assembly-v1.py')
_raw = _entry.read_bytes()
if len(_raw) != 2036 or hashlib.sha256(_raw).hexdigest() != 'f3c3674706f0a3bc047bf1fc319652bb409560fe07b3e58630f8292e39bf52b6':
    raise ValueError('Frozen original entry assembly')
_tree = ast.parse(_raw); _main = _tree.body.pop()
if not (isinstance(_main,ast.If) and ast.unparse(_main.test)=="__name__ == '__main__'"):
    raise ValueError('Original final assembly entry')
exec(compile(_tree,str(_physical),'exec'),globals())
PREFIX = 'grpo31-original-M1-compiler-ready-recovery-resume-20261011-'
PREPARATION = HERE / (PREFIX+'preparation-v1.json')
WORKER = HERE / (PREFIX+'worker-v1.py')
SITE = HERE / (PREFIX+'site-v1.py')
_startup_route = route
_startup_activation_tree = activation_tree
_startup_worker_tree = worker_tree
_startup_manifest_gate = manifest_gate
_startup_build = build


def runtime():
    prep = json.loads(PREPARATION.read_bytes()); ref = prep['packet']['runtime-v1.py']
    path = HERE / (PREFIX+'runtime-v1.py')
    require(ref['path']==str(path),'One exact private runtime provider')
    raw = path.read_bytes()
    require(len(raw)==ref['bytes'] and sha(raw)==ref['sha256'],'Frozen private runtime source')
    module=ModuleType('_private_original_M1_runtime');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),module.__dict__)
    return module


def route():
    module = _startup_route(); original = module.private_runner_tree
    core = runtime().capture_core()
    module.private_runner_tree = lambda: core.runner_tree(original())
    return module


def activation_tree():
    tree = _startup_activation_tree()
    original = copy.deepcopy(tree)
    loader = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_PinnedLoader')
    execute = next(n for n in loader.body if isinstance(n,ast.FunctionDef) and n.name=='_exec_pinned')
    binding = next(n for n in execute.body if isinstance(n,ast.If) and ast.unparse(n.test)=='name == _private_target')
    additions = [ast.parse(statement).body[0] for statement in (
        "module.__dict__['_m1_install_capture'] = _private_M1_install",
        "module.__dict__['_m1_prepare_capture'] = _private_M1_prepare",
        "module.__dict__['_m1_finish_capture'] = _private_M1_finish")]
    binding.body.extend(additions)
    inverse = copy.deepcopy(tree)
    inv = next(n for n in ast.walk(inverse) if isinstance(n,ast.If)
               and ast.unparse(n.test)=='name == _private_target')
    inv.body=inv.body[:-3]
    require(ast.dump(inverse)==ast.dump(original),'Whole activation inverse except three private M1 globals')
    return ast.fix_missing_locations(tree)


def provenance(name):
    if name!=TARGET:return None
    r=route(); helper=runtime()
    return dict(original_staged_runner_sha256=r.RUNNER_SHA,companion_route_sha256=PINS[str(ROUTE)],
        compiled_AST_sha256=sha(ast.dump(r.private_runner_tree(),include_attributes=False).encode()),
        native_runner_inverse_verified=True,
        transformation='Original startup metadata plus selected diagnostic M1 install/prepared/replay hooks',
        private_capture_core_sha256=helper.CAPTURE_SHA,
        capture_transform='Exact internal sampler-warmup skip and original-first-request scope label only')


def private_activate():
    helper=runtime()
    namespace=dict(__file__=str(ACTIVATION),__name__='_private_actor_activation',
        _private_target=TARGET,_private_runner_tree=route().private_runner_tree,
        _private_export=export_startup,_private_provenance=provenance,
        _private_M1_prepare=helper.prepare_capture,_private_M1_finish=helper.finish_capture)
    # The assembly can be composed in a plain namespace; use its actual functions
    # instead of requiring an unregistered ModuleType in sys.modules.
    namespace['_private_M1_install']=lambda runner:helper.install_capture(runner,_assembly_view())
    exec(compile(activation_tree(),str(ACTIVATION)+':private_M1_runtime','exec'),namespace)
    namespace['activate']()


def _assembly_view():
    return type('PrivateAssemblyView',(),dict(record=staticmethod(record),manifest_gate=staticmethod(manifest_gate),ENV=ENV))


def worker_tree():
    tree = _startup_worker_tree(); original=copy.deepcopy(tree)
    matches=0
    for node in ast.walk(tree):
        if (isinstance(node,ast.Tuple) and all(isinstance(n,ast.Constant) for n in node.elts)
                and ast.literal_eval(node)==('imports','capture','resident','cache','startup')):
            node.elts.append(ast.Constant('M1'));matches+=1
    require(matches==1,'One private M1 export directory; unchanged worker/env/native exec')
    inverse=copy.deepcopy(tree)
    for node in ast.walk(inverse):
        if isinstance(node,ast.Tuple) and node.elts and isinstance(node.elts[-1],ast.Constant) and node.elts[-1].value=='M1':node.elts.pop()
    require(ast.dump(inverse)==ast.dump(original),'Whole original worker inverse except M1 directory')
    return ast.fix_missing_locations(tree)


def manifest_gate(path,runtime=False):
    manifest,d=_startup_manifest_gate(path,runtime=runtime)
    globals()['runtime']().admission(_assembly_view(),manifest)
    return manifest,d


def build(admission_spec,runtime_spec=None):
    require(runtime_spec is not None,'Separate fresh root M1 runtime authority required')
    manifest=_startup_build(admission_spec)
    manifest['original_M1_runtime']=dict(schema='grpo31_original_M1_private_runtime_extension_v1',admission=runtime_spec)
    runtime().admission(_assembly_view(),manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true');parser.add_argument('--admission');parser.add_argument('--runtime-admission')
    args=parser.parse_args()
    if not args.build:
        require(not args.admission and not args.runtime_admission,'Default-off no authority inputs')
        print(json.dumps(dict(status='DEFAULT_OFF_PRIVATE_ORIGINAL_REQUEST_M1_ASSEMBLY',actor_launches=0)));return
    require(args.admission and args.runtime_admission,'Two separate fresh root authority files')
    def ref(path):
        path=Path(path)
        require(path.is_absolute() and path==path.resolve() and not path.is_symlink()
                and path.is_file() and 0<path.stat().st_size<=65536,'Canonical authority64KiB before read')
        raw=path.read_bytes();require(len(raw)<=65536,'Bounded authority read')
        return dict(path=str(path),bytes=len(raw),sha256=sha(raw))
    print(json.dumps(build(ref(args.admission),ref(args.runtime_admission)),indent=2))


if __name__=='__main__':main()
