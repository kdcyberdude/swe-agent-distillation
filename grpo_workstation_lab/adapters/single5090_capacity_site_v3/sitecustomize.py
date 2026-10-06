"""Exact ROOT balanced PP1 capacity namespace; no training capture hooks."""
import json
import os
from pathlib import Path
import stat

if 'GRPO_SINGLE5090_CAPACITY' in os.environ:
    try:
        import single5090_capacity_numeric_v3 as numeric
        path = Path(os.environ['GRPO_SINGLE5090_CAPACITY_MANIFEST']).resolve()
        manifest = json.loads(path.read_text())
        numeric.configure_namespace(manifest['id'], manifest['resource_request']['physical_gpu_indices'][0])
        assert path == numeric.OUT / 'manifest.json' and manifest['unit'] == numeric.UNIT
        assert manifest['capacity_manifest_kind'] == 'single5090_current_boot_balanced_capacity_v3'
        assert manifest['capacity_lengths'] == {'prompt':16384,'completion':16384,'combined':32768}
        assert manifest['root_authorized_once'] is True and numeric.UNIT in Path('/proc/self/cgroup').read_text()
        assert os.environ.get('INVOCATION_ID') and os.environ['CUDA_VISIBLE_DEVICES'] == str(numeric.GPU)
        info = numeric.OUT.lstat()
        assert stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700
        for source in (Path(__file__).resolve(), Path(numeric.__file__).resolve(), numeric._source, Path(numeric._prior.__file__)):
            assert manifest['source_sha256'][str(source.relative_to(numeric.ROOT))] == numeric.hashlib.sha256(source.read_bytes()).hexdigest()
        numeric.install()
    except BaseException as error:
        os.write(2, f'PP1 balanced capacity activation failed: {type(error).__name__}: {error}\n'.encode())
        os._exit(86)
