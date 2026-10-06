"""Opt-in PP1 successor; activation and ordinary sampler/head math stay frozen."""
import os
from pathlib import Path
import re
import stat

if 'GRPO_LAB_V2_RESIDENT_ENABLE' in os.environ:
    try:
        import native_current_density_probe_v1 as source
        import single5090_native_policy_geometry_v1 as geometry
        manifest_path = Path(os.environ['GRPO_LAB_CURRENT_HEAD_MANIFEST']).resolve()
        manifest = source.load(manifest_path)
        artifact = source.LAB / 'experiments' / manifest['id']
        source.require(re.fullmatch('RESUMHEADPP1[A-Z0-9]{1,48}', manifest['id'])
            and manifest_path == artifact / 'manifest.json'
            and manifest['actor_manifest_kind'] == 'single5090_native_current_head_actor_v1'
            and manifest['native_policy_geometry'] == geometry.GEOMETRY
            and manifest.get('root_authorized_once') is True
            and manifest['unit'] == 'grpo-lab-' + manifest['id'].lower() + '.service'
            and manifest['unit'] in Path('/proc/self/cgroup').read_text()
            and os.environ.get('INVOCATION_ID') and os.environ['GRPO_LAB_V2_RESIDENT_ENABLE'] == '1'
            and os.environ['CUDA_VISIBLE_DEVICES'] in ('0', '1', '5'), 'Exact root-owned PP1 startup required')
        for name, variable in (('imports', 'GRPO_LAB_V2_IMPORT_DIR'), ('capture', 'GRPO_LAB_CAPTURE_DIR'),
            ('resident', 'GRPO_LAB_V2_RESIDENT_DIR')):
            path = artifact / name
            info = path.lstat()
            source.require(os.environ[variable] == str(path) and stat.S_ISDIR(info.st_mode)
                and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700,
                'Private exact PP1 receipt directory required')
        for path in (Path(__file__).resolve(), Path(geometry.__file__).resolve(),
            source.LAB / 'adapters/single5090_native_resident_v1.py',
            source.LAB / 'adapters/single5090_native_policy_verify_v1.py'):
            source.require(manifest['source_sha256'].get(str(path.relative_to(source.ROOT))) == source.sha(path),
                'PP1 startup source pin missing')
        for relative, digest in manifest['source_sha256'].items():
            source.require(source.sha(source.ROOT / relative) == digest, 'Pinned PP1 startup source changed: ' + relative)
        geometry.capacity_gate(manifest['actual_single5090_capacity'])
        from vllm30_v2_activation_v5 import activate
        activate()
        from single5090_native_resident_v1 import install as install_resident
        policy_version = manifest['current_head_capture']['policy_version']
        install_resident(updated_policy=policy_version != 'base')
        if policy_version == 'base':
            from native_current_head_capture_v1 import install as install_head
        else:
            from native_current_head_adapter_capture_v1 import install as install_head
        install_head()
        from native_current_head_scheduler_finish_v1 import install as install_finish
        install_finish()
        source.save(artifact / 'imports' / f'pp1-policy-scope-{os.getpid()}.json', {
            'pid': os.getpid(), 'invocation_id': os.environ['INVOCATION_ID'],
            'manifest_sha256': source.sha(manifest_path), 'source_sha256': manifest['source_sha256'],
            'native_policy_geometry': geometry.GEOMETRY, 'policy_version': policy_version,
            'actual_single5090_capacity_sha256': manifest['actual_single5090_capacity']['sha256'],
            'ordinary_sampler_and_independent_head_math_unchanged': True})
    except BaseException as error:
        os.write(2, f'PP1 policy activation failed: {type(error).__name__}: {error}\n'.encode())
        os._exit(86)
