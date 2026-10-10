"""Default-off original parent; admit only the reviewed private worker command."""
import ast
import hashlib
from pathlib import Path

_physical = Path(__file__).resolve()
_entry = _physical.with_name('grpo31-private-startup-entry-recovery-resume-20261011-parent-v1.py')
if _entry.stat().st_size != 1811:
    raise ValueError('Exact frozen entry parent size')
_entry_bytes = _entry.read_bytes()
if hashlib.sha256(_entry_bytes).hexdigest() != 'a8453aea145afe2801f753ea9421eea682c046445416302dd35694258bfdd56a':
    raise ValueError('Exact frozen entry parent SHA')
_tree = ast.parse(_entry_bytes)
_entry_main = _tree.body.pop()
if not (isinstance(_entry_main, ast.If) and ast.unparse(_entry_main.test) == "__name__ == '__main__'"):
    raise ValueError('Exact frozen entry parent main')
exec(compile(_tree, str(_physical), 'exec'), globals())
_prior_compiled = _compiled
_before = "PREFIX = 'grpo31-private-startup-entry-recovery-resume-20261011-'"
_after = "PREFIX = 'grpo31-private-startup-command-recovery-resume-20261011-'"
if _compiled.count(_before) != 1:
    raise ValueError('One parent preparation namespace')
_compiled = _compiled.replace(_before, _after)
if _compiled.replace(_after, _before) != _prior_compiled:
    raise ValueError('Whole original parent body inverse')
PREFIX = 'grpo31-private-startup-command-recovery-resume-20261011-'
PREPARATION = HERE / (PREFIX + 'parent-preparation-v1.json')
WORKER = HERE / 'grpo31-private-startup-entry-recovery-resume-20261011-worker-v1.py'
WORKER_SHA = '3a78e843caaecb4f2dcf642493a2325b5f0dc4086746b8cd84250cd03248c3d1'


def authority():
    module = _original_authority()
    module.ASSEMBLY = HERE / 'grpo31-private-startup-entry-recovery-resume-20261011-assembly-v1.py'
    module.ASSEMBLY_SHA = 'f3c3674706f0a3bc047bf1fc319652bb409560fe07b3e58630f8292e39bf52b6'
    prior = module.load(module.PRIOR, module.PRIOR_SHA)
    original = frozen(module.PRIOR, module.PRIOR_SHA).decode()
    fn = next(n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef) and n.name == 'owned_startup_command')
    body = ast.get_source_segment(original, fn)
    before = "'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'"
    after = "'grpo31-private-startup-entry-recovery-resume-20261011-worker-v1.py'"
    require(body.count(before) == 1, 'One expected reviewed worker literal')
    repaired = body.replace(before, after)
    require(repaired.replace(after, before) == body, 'Whole owned command inverse')
    namespace = dict(prior.__dict__)
    exec(compile(repaired, str(module.PRIOR) + ':private_reviewed_worker', 'exec'), namespace)

    def owned_startup_command(manifest, cpus):
        _, ref = prior.metadata(WORKER, WORKER_SHA)
        require(ref['bytes'] == 1280 and manifest['source_sha256'].get(str(WORKER.relative_to(ROOT))) == WORKER_SHA,
                'Exact reviewed worker file and sealed source pin')
        return namespace['owned_startup_command'](manifest, cpus)

    module.owned_startup_command = owned_startup_command
    module._command_prior = prior
    module._original_command_source = body
    module._repaired_command_source = repaired
    return module


if __name__ == '__main__':
    main()
