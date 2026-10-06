"""Fresh root-selected namespace for the unchanged base current-head actor."""
import re
from types import FunctionType

import resume_head_acting_actor_parent_v2 as _base_source_v3

for name, value in _base_source_v3.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

IDENT = UNIT = OUT = TMP = PORT = None
SITE = LAB / 'adapters/resume_head_acting_activation_site_v3'
MODEL_RECEIPT = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'
_namespaced_build = None


def configure_namespace(identity, port):
    global IDENT, UNIT, OUT, TMP, PORT, _namespaced_build
    assert type(identity) is str and re.fullmatch(r'RESUMHEADBASE[A-Z0-9]{1,48}', identity)
    assert type(port) is int and 1024 <= port <= 65535
    IDENT, PORT = identity, port
    UNIT = 'grpo-lab-' + identity.lower() + '.service'
    OUT = LAB / 'experiments' / identity
    TMP = Path('/tmp/rshb-' + hashlib.sha256(identity.encode()).hexdigest()[:16] + '-u' + str(os.getuid()))
    for name, value in _base_source_v3.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is _base_source_v3.__dict__ and name not in ('main', 'build'):
            constants = tuple(str(port) if item == '8036' else port if item == 8036 else item for item in value.__code__.co_consts)
            bound = FunctionType(value.__code__.replace(co_consts=constants), globals(), value.__name__, value.__defaults__, value.__closure__)
            bound.__kwdefaults__ = value.__kwdefaults__
            globals()[name] = bound
    constants = tuple(str(port) if item == '8036' else port if item == 8036 else item for item in _base_source_v3.build.__code__.co_consts)
    _namespaced_build = FunctionType(_base_source_v3.build.__code__.replace(co_consts=constants), globals())


def build():
    assert IDENT and PORT
    manifest = _namespaced_build()
    paths = (Path(_base_source_v3.__file__), _base_source_v3.SITE / 'sitecustomize.py')
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    manifest.update(actor_manifest_kind='resum_native_current_head_base_actor_v3', private_TMP=str(TMP))
    assert manifest['id'] == IDENT and manifest['resource_request']['ports'] == [PORT]
    assert manifest['resource_request']['physical_gpu_indices'] == [0, 1, 5]
    assert manifest['current_head_capture'] == HEAD_CONTRACT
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
        assert manifest['actor_manifest_kind'] == 'resum_native_current_head_base_actor_v3'
        configure_namespace(manifest['id'], manifest['resource_request']['ports'][0])
        assert args.manifest.resolve() == OUT / 'manifest.json' and manifest['unit'] == UNIT and manifest['private_TMP'] == str(TMP)
        assert manifest.get('root_authorized_once') is True and manifest['current_head_capture'] == HEAD_CONTRACT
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
