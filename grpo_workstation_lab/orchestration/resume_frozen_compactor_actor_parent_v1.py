"""Fresh root namespace for the unchanged PP3 frozen base compactor."""
import ast
import inspect
import re
from types import FunctionType

import resume_acting_actor_parent_v2 as _frozen_source_v1

for name, value in _frozen_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

IDENT = UNIT = OUT = TMP = PORT = None
SITE = LAB / 'adapters/resume_frozen_compactor_activation_site_v1'
_namespaced_build = None


def configure_namespace(identity, port):
    global IDENT, UNIT, OUT, TMP, PORT, _namespaced_build
    assert type(identity) is str and re.fullmatch(r'RESUMFROZEN[A-Z0-9]{1,48}', identity)
    assert type(port) is int and 1024 <= port <= 65535
    IDENT, PORT = identity, port
    UNIT = 'grpo-lab-' + identity.lower() + '.service'
    OUT = LAB / 'experiments' / identity
    TMP = Path('/tmp/rsfc-' + hashlib.sha256(identity.encode()).hexdigest()[:16] + '-u' + str(os.getuid()))
    for name, value in _frozen_source_v1.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is _frozen_source_v1.__dict__ and name not in ('main', 'build', 'worker'):
            constants = tuple(str(port) if item == '8032' else port if item == 8032 else 12000 if item == 7200 else item for item in value.__code__.co_consts)
            bound = FunctionType(value.__code__.replace(co_consts=constants), globals(), value.__name__, value.__defaults__, value.__closure__)
            bound.__kwdefaults__ = value.__kwdefaults__
            globals()[name] = bound
    code = _frozen_source_v1.build.__code__
    constants = tuple(port if item == 8032 else 12000 if item == 7200 else item for item in code.co_consts)
    _namespaced_build = FunctionType(code.replace(co_consts=constants), globals())
    tree = ast.parse(inspect.getsource(_frozen_source_v1.worker))
    inserted = 0
    for index, statement in enumerate(tree.body[0].body):
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call) and ast.unparse(statement.value.func) == 'ownership.create' and 'server_config.json' in ast.unparse(statement):
            tree.body[0].body[index:index] = ast.parse("env['GRPO_LAB_FROZEN_COMPACTOR_MANIFEST'] = str(path)").body
            inserted += 1
            break
    assert inserted == 1, 'Exact original worker activation boundary required'
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())


def build():
    assert IDENT and PORT
    manifest = _namespaced_build()
    paths = (Path(_frozen_source_v1.__file__), _frozen_source_v1.SITE / 'sitecustomize.py')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    manifest.update(actor_manifest_kind='resum_frozen_compactor_actor_v1', root_authorized_once=True,
        private_TMP=str(TMP), frozen_policy=True, current_head_capture_enabled=False,
        scope='Unchanged compiled93 32k frozen base compactor in a fresh root-owned private PP3 GPU2/3/4 namespace.')
    assert manifest['resource_request']['ports'] == [PORT] and manifest['resource_request']['timeout_seconds'] == 12000
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--id')
    parser.add_argument('--port', type=int)
    args = parser.parse_args()
    if args.worker:
        assert not args.execute and args.manifest and not args.id and args.port is None
        manifest = load(args.manifest)
        assert manifest['actor_manifest_kind'] == 'resum_frozen_compactor_actor_v1'
        configure_namespace(manifest['id'], manifest['resource_request']['ports'][0])
        assert args.manifest.resolve() == OUT / 'manifest.json' and manifest['unit'] == UNIT and manifest['private_TMP'] == str(TMP)
        assert manifest.get('root_authorized_once') is True
        worker(args.manifest); return
    assert args.manifest is None
    configure_namespace(args.id, args.port)
    manifest = build()
    if not args.execute:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'manifest': manifest})); return
    resources = parent.resource_preflight([manifest])
    assert not TMP.exists() and not TMP.is_symlink()
    allowed = [manifest['command'][2:], manifest['actor_argv'],
        [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
    owner = parent.launch(manifest, manifest['source_sha256'], resources, allowed=allowed)
    print(json.dumps({'launched': IDENT, 'original_owner': owner, 'resources': resources}), flush=True)


if __name__ == '__main__':
    main()
