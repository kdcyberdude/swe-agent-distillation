"""Fresh root-selected namespace for each unchanged-source updated policy epoch."""
import re
from types import FunctionType

import resume_head_updated_acting_actor_parent_v1 as _namespace_source_v2

for name, value in _namespace_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _namespace_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _namespace_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

IDENT = UNIT = OUT = TMP = PORT = None
HEAD_CONTRACT = None
SITE = LAB / 'adapters/resume_head_updated_acting_activation_site_v2'
_namespaced_build = build


def configure_namespace(identity, port):
    global IDENT, UNIT, OUT, TMP, PORT, HEAD_CONTRACT, _namespaced_build
    assert type(identity) is str and re.fullmatch(r'RESUMHEADUPDATED[A-Z0-9]{1,48}', identity)
    assert type(port) is int and 1024 <= port <= 65535
    IDENT, PORT = identity, port
    UNIT = 'grpo-lab-' + identity.lower() + '.service'
    OUT = LAB / 'experiments' / identity
    TMP = Path('/tmp/rshu-' + hashlib.sha256(identity.encode()).hexdigest()[:16] + '-u' + str(os.getuid()))
    HEAD_CONTRACT = None
    # Rebind from sealed V1 each time so a previous epoch's port cannot persist.
    for name, value in _namespace_source_v2.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is _namespace_source_v2.__dict__ and name not in ('main', 'build'):
            constants = tuple(str(port) if item == '8038' else port if item == 8038 else item for item in value.__code__.co_consts)
            bound = FunctionType(value.__code__.replace(co_consts=constants), globals(), value.__name__, value.__defaults__, value.__closure__)
            bound.__kwdefaults__ = value.__kwdefaults__
            globals()[name] = bound
    _namespaced_build = FunctionType(_namespace_source_v2.build.__code__, globals())


def build():
    assert IDENT and PORT and HEAD_CONTRACT is not None
    manifest = _namespaced_build()
    paths = (Path(_namespace_source_v2.__file__), _namespace_source_v2.SITE / 'sitecustomize.py')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    manifest.update(actor_manifest_kind='resum_native_current_head_updated_actor_v2', private_TMP=str(TMP))
    assert manifest['resource_request']['ports'] == [PORT] and manifest['id'] == IDENT
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--id')
    parser.add_argument('--port', type=int)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--policy-version')
    parser.add_argument('--policy-alias')
    parser.add_argument('--policy-checkpoint')
    args = parser.parse_args()
    export = (args.adapter, args.policy_version, args.policy_alias, args.policy_checkpoint)
    if args.worker:
        assert not args.execute and args.manifest and not args.id and args.port is None and not any(export)
        manifest = load(args.manifest)
        assert manifest['actor_manifest_kind'] == 'resum_native_current_head_updated_actor_v2'
        configure_namespace(manifest['id'], manifest['resource_request']['ports'][0])
        assert args.manifest.resolve() == OUT / 'manifest.json' and manifest['unit'] == UNIT and manifest['private_TMP'] == str(TMP)
        assert manifest.get('root_authorized_once') is True
        for relative, digest in manifest['source_sha256'].items():
            assert sha(ROOT / relative) == digest
        config = manifest['current_head_capture']
        configure_actual_export(Path(config['adapter_directory']), config['policy_version'], config['policy_alias'],
            config['policy_checkpoint'], config['adapter_files_sha256'])
        worker(args.manifest); return
    assert args.manifest is None
    if args.id is None and args.port is None and not args.execute and not any(export):
        print(json.dumps({'status': 'CPU_source_only_root_namespace_and_actual_export_required',
            'required_arguments': ['--id', '--port', '--adapter', '--policy-version', '--policy-alias', '--policy-checkpoint'],
            'actual_export_identity': None, 'manifest_created': False, 'launch_performed': False})); return
    configure_namespace(args.id, args.port)
    if not any(export) and not args.execute:
        print(json.dumps(source_template())); return
    assert all(export), 'Every real exported policy argument is required'
    configure_actual_export(*export)
    manifest = build()
    if not args.execute:
        print(json.dumps({'status': 'CPU_actual_export_dry_no_actions', 'manifest': manifest})); return
    resources = parent.resource_preflight([manifest])
    assert not TMP.exists() and not TMP.is_symlink()
    allowed = [manifest['command'][2:], manifest['actor_argv'],
        [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
    owner = parent.launch(manifest, manifest['source_sha256'], resources, allowed=allowed)
    print(json.dumps({'launched': IDENT, 'original_owner': owner, 'resources': resources}), flush=True)


if __name__ == '__main__':
    main()
