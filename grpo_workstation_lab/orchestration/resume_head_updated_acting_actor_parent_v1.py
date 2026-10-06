"""Source-ready updated actor; actual immutable V4 export arguments are required."""
from pathlib import Path
from types import FunctionType

import resume_head_acting_actor_parent_v2 as _updated_parent_source_v1
import native_current_head_adapter_contract_v1 as adapter

for name, value in _updated_parent_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

IDENT = 'RESUMHEADUPDATEDACTING5090V1'
UNIT = 'grpo-lab-resumheadupdatedacting5090v1.service'
OUT = LAB / 'experiments' / IDENT
TMP = Path(f'/tmp/rsghu5090v1-u{os.getuid()}')
SITE = LAB / 'adapters/resume_head_updated_acting_activation_site_v1'
HEAD_CONTRACT = None
LEARNER_PACKET = LAB / 'reports/resum_grpo_training_native_value_v4_CPU_candidate.json'
LEARNER_PACKET_SHA = '4f37115d9d47a1bac46a7eea40108d6d56ca47fb8e586c06221f49e1d3ee5a93'


def _updated_literal(value):
    if value == '8036':
        return '8038'
    if value == 8036:
        return 8038
    if value == 'none_loaded':
        return 'configured_nonzero_adapter_id1_load_and_selection_pending'
    return value


for name, value in _updated_parent_source_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _updated_parent_source_v1.__dict__:
        code = value.__code__.replace(co_consts=tuple(_updated_literal(item) for item in value.__code__.co_consts))
        bound = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_numeric_argv = actor_argv
_updated_base_build = build


def verify_actual_export(config):
    """CPU verification only; metadata does not claim actual GPU resume occurred."""
    import resum_grpo_training_native_value_v4 as learner
    assert sha(LEARNER_PACKET) == LEARNER_PACKET_SHA
    packet = load(LEARNER_PACKET)
    assert all(sha(ROOT / relative) == value for relative, value in packet['source_sha256'].items())
    learner.configure_policy_factory(learner.POLICY_FACTORIES[0])
    identity = adapter.export_identity({'current_head_capture': config})
    directory = Path(identity['path'])
    state = load(directory / 'training_state.json')
    assert state['contract'] == learner.CONTRACT and state['source_sha256'] == packet['source_sha256']
    for rank, hashes in state['rank_state_sha256'].items():
        for name, digest in hashes.items():
            assert sha(directory / f'{name}-rank{rank}.pt') == digest
    return identity


def configure_actual_export(directory, version, alias, checkpoint, pinned_files=None):
    global HEAD_CONTRACT
    directory = Path(directory)
    assert directory.is_absolute() and directory.resolve(strict=True) == directory
    assert type(alias) is str and alias and '=' not in alias and not any(character.isspace() for character in alias)
    files = pinned_files if pinned_files is not None else {name: sha(directory / name) for name in adapter.FILES}
    config = {'enabled': True, 'density_basis': adapter.BASIS, 'policy_version': version, 'policy_alias': alias,
        'policy_checkpoint': checkpoint, 'base_checkpoint_sha256': adapter.BASE_SHA, 'single_update_only': True,
        'combined_token_ceiling': 32768, 'adapter_directory': str(directory), 'adapter_lora_id': 1,
        'adapter_files_sha256': files}
    verify_actual_export(config)
    HEAD_CONTRACT = config
    return config


def actor_argv():
    args = _numeric_argv()
    assert HEAD_CONTRACT is not None, 'Actual exported policy arguments are required'
    return args + ['--lora-modules', HEAD_CONTRACT['policy_alias'] + '=' + HEAD_CONTRACT['adapter_directory']]


def build():
    assert HEAD_CONTRACT is not None, 'Actual exported policy arguments are required'
    verify_actual_export(HEAD_CONTRACT)
    manifest = _updated_base_build()
    packet = LAB / 'reports/native_current_head_adapter_v1_CPU_candidate.json'
    closure = load(packet)['source_sha256']
    assert all(sha(ROOT / relative) == value for relative, value in closure.items())
    manifest['source_sha256'].update(closure)
    paths = [Path(_updated_parent_source_v1.__file__), _updated_parent_source_v1.SITE / 'sitecustomize.py',
        packet, LEARNER_PACKET]
    paths += [Path(HEAD_CONTRACT['adapter_directory']) / name for name in adapter.FILES]
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    manifest['command'][2] = str(ROOT / 'benchmarks/.venv/bin/python')
    manifest.update(scope='Unchanged ordinary native backbone/head with exact immutable V4 nonzero export, selected all3PP adapter bytes and admitted-request finish gates.',
        base_policy_identifier=POLICY_CHECKPOINT, actual_export_identity=verify_actual_export(HEAD_CONTRACT),
        actual_GPU_resume_verified_by_this_CPU_parent=False,
        root_verified_actual_update_export_resume_required_before_launch=True,
        full_resident_adapter_equivalence_claim=False)
    return manifest


def source_template():
    return {'status': 'CPU_source_template_only_actual_export_required', 'id': IDENT, 'unit': UNIT,
        'resource_request': parent.request(OUT, [0, 1, 5], 8038, ram=64, cpu=8, timeout=12000),
        'numeric_actor_argv_without_required_real_adapter': _numeric_argv(),
        'required_actual_arguments': ['--adapter', '--policy-version', '--policy-alias', '--policy-checkpoint'],
        'actual_export_identity': None, 'manifest_created': False, 'launch_performed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--policy-version')
    parser.add_argument('--policy-alias')
    parser.add_argument('--policy-checkpoint')
    args = parser.parse_args()
    values = (args.adapter, args.policy_version, args.policy_alias, args.policy_checkpoint)
    if args.worker:
        assert not args.execute and args.manifest and not any(values)
        assert args.manifest.resolve() == OUT / 'manifest.json'
        manifest = load(args.manifest)
        assert manifest.get('root_authorized_once') is True and manifest['id'] == IDENT and manifest['unit'] == UNIT
        for relative, digest in manifest['source_sha256'].items():
            assert sha(ROOT / relative) == digest
        config = manifest['current_head_capture']
        configure_actual_export(Path(config['adapter_directory']), config['policy_version'], config['policy_alias'],
            config['policy_checkpoint'], config['adapter_files_sha256'])
        worker(args.manifest)
        return
    assert args.manifest is None
    if not any(values) and not args.execute:
        print(json.dumps(source_template())); return
    assert all(values), 'All actual exported directory/version/alias/checkpoint arguments are required'
    configure_actual_export(*values)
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
