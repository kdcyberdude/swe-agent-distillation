"""Default-off original owned parent plus one exact diagnostic ACTING request."""
import ast
import hashlib
from pathlib import Path

_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-private-startup-command-recovery-resume-20261011-parent-v1.py')
_raw=_prior.read_bytes()
if len(_raw)!=3209 or hashlib.sha256(_raw).hexdigest()!='a421e27b6b8afa876560cc5104dcd1a90eddf028ec4ace01bc2684f8a41577fe':
    raise ValueError('Frozen original command-recovery parent')
_tree=ast.parse(_raw);_entry=_tree.body.pop()
if not (isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'"):
    raise ValueError('Original final parent entry')
exec(compile(_tree,str(_physical),'exec'),globals())
_startup_compiled=_compiled
_seams=[
    ("PREFIX = 'grpo31-private-startup-command-recovery-resume-20261011-'",
     "PREFIX = 'grpo31-original-M1-compiler-ready-recovery-resume-20261011-'"),
    ('    started = time.monotonic(); a = authority(); old = a.load(a.PRIOR, a.PRIOR_SHA)',
     '    runtime_support().cleanup_API_preflight()\n    started = time.monotonic(); a = authority(); old = a.load(a.PRIOR, a.PRIOR_SHA)'),
    ('raw = path.read_bytes(); metadata_bytes += len(raw);',
     'raw = runtime_support().content_read(path,info); metadata_bytes += len(raw);'),
    ("require(path.stat() == info, 'Stable completed startup export')",
     "require(runtime_support().content_identity(path.lstat()) == runtime_support().content_identity(info), 'Stable completed startup export')"),
    ('        cleanup_function(lease, own, ops)(owner, out); released = True\n        result = dict(',
     "        require(witness is not None, 'Actual original owned startup witness before diagnostic request')\n"
     "        request_capture=runtime_support().request_and_capture(assembly,ops,owner,row,witness,manifest,out,owner_gate=lambda:own.identity(ops,manifest['unit'],owner['allowed_cmdlines'],invocation=owner['invocation_id']),ready_deadline=started+270)\n"
     '        cleanup_function(lease, own, ops)(owner, out); released = True\n        result = dict('),
    ("schema='grpo31_bounded_private_startup_parent_result_v1'",
     "schema='grpo31_original_M1_private_runtime_parent_result_v1',request_capture=request_capture"),
    ('HTTP_ready_tested=False,serving_M1_calibration_eligible=False,',
     'HTTP_ready_tested=True,serving_M1_calibration_eligible=False,'),
]
_compiled=_startup_compiled
for _before,_after in _seams:
    require(_compiled.count(_before)==1,'One declared original-request parent seam')
    _compiled=_compiled.replace(_before,_after)
_inverse=_compiled
for _before,_after in reversed(_seams):_inverse=_inverse.replace(_after,_before)
require(_inverse==_startup_compiled,'Whole original parent inverse except declared diagnostic reader/request/API seams')
_tree=ast.parse(_compiled);_entry=_tree.body.pop()
require(isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'",'Original parent physical entry')
exec(compile(_tree,str(_physical),'exec'),globals())


def packet(name):
    raw=PREPARATION.read_bytes();require(len(raw)<=2**20,'Bounded private parent preparation')
    return json.loads(raw)['packet'][name]


def runtime_support():
    ref=packet('runtime-v1.py');path=HERE/(PREFIX+'runtime-v1.py')
    require(ref['path']==str(path),'Exact private runtime support path')
    raw=frozen(path,ref['sha256']);require(len(raw)==ref['bytes'],'Exact runtime support bytes')
    module=ModuleType('_private_original_M1_runtime');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),module.__dict__);return module


def authority():
    module=_original_authority()
    assembly=packet('assembly-v1.py');worker=packet('worker-v1.py')
    require(assembly['path']==str(HERE/(PREFIX+'assembly-v1.py'))
            and worker['path']==str(HERE/(PREFIX+'worker-v1.py')),'Exact private actor providers')
    module.ASSEMBLY=Path(assembly['path']);module.ASSEMBLY_SHA=assembly['sha256']
    prior=module.load(module.PRIOR,module.PRIOR_SHA)
    original=frozen(module.PRIOR,module.PRIOR_SHA).decode()
    fn=next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='owned_startup_command')
    body=ast.get_source_segment(original,fn)
    before="'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'"
    after="'"+PREFIX+"worker-v1.py'"
    require(body.count(before)==1,'One expected original worker literal')
    repaired=body.replace(before,after)
    require(repaired.replace(after,before)==body,'Whole actual owned command inverse except private worker identity')
    namespace=dict(prior.__dict__)
    exec(compile(repaired,str(module.PRIOR)+':private_original_M1_worker','exec'),namespace)
    def owned_startup_command(manifest,cpus):
        path=Path(worker['path']);_,ref=prior.metadata(path,worker['sha256'])
        require(ref==worker and manifest['source_sha256'].get(str(path.relative_to(ROOT)))==worker['sha256'],
                'Exact private worker bytes/SHA and sealed source pin')
        return namespace['owned_startup_command'](manifest,cpus)
    module.owned_startup_command=owned_startup_command
    module._command_prior=prior;module._original_command_source=body;module._repaired_command_source=repaired
    return module


if __name__=='__main__':main()
