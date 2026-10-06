"""HELD ROOT entry: install complete parent gates before any phase dispatch."""
import time
ROOT_MLP_ENTRY_STARTED = time.monotonic_ns()
from pathlib import Path
import launch_BASE_shared_host_MLP_cycle_parent_v1 as parent

original_build = parent.build
original_build_packed = parent.build_packed


def build(identity):
    manifest, payloads = original_build(identity)
    before, after = str(Path(parent.__file__).resolve()), str(Path(__file__).resolve())
    for key in ('coordinator_command', 'shared_gpu_builder_command', 'command'):
        if manifest[key].count(before) != 1:
            raise RuntimeError('One exact preserved parent entry required: ' + key)
        manifest[key] = [after if value == before else value for value in manifest[key]]
    relative = str(Path(after).relative_to(parent.ROOT))
    digest = parent.history.stream_sha(Path(after))
    if manifest['source_sha256'].get(relative, digest) != digest:
        raise RuntimeError('ROOT entry conflicts with reviewed source pins')
    manifest['source_sha256'][relative] = digest
    return manifest, payloads


def build_packed(path):
    parent.review_gate(parent.json.loads(path.read_text()))
    return original_build_packed(path)


def main():
    parent.ENTRY_STARTED = ROOT_MLP_ENTRY_STARTED
    parent.build = build
    parent.build_packed = build_packed
    parent.main()


if __name__ == '__main__':
    main()
