"""ROOT launch boundary carrying all independently reviewed source pins."""
import argparse
from pathlib import Path
import launch_BASE_shared_host_cycle_parent_v2 as parent

original_build = parent.build


def include_reviewed_sources(manifest, packet):
    for relative, digest in packet['source_sha256'].items():
        old = manifest['source_sha256'].get(relative)
        if old is not None and old != digest:
            raise RuntimeError('Reviewed source conflicts with existing admission: ' + relative)
        manifest['source_sha256'][relative] = digest
    return manifest


def build(identity):
    manifest, payloads = original_build(identity)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--packet', type=Path); parser.add_argument('--packet-sha')
    args, _ = parser.parse_known_args()
    if args.packet:
        packet = parent.original.c.checked(args.packet, args.packet_sha)
        include_reviewed_sources(manifest, packet)
    path = Path(__file__).resolve()
    manifest['source_sha256'][str(path.relative_to(parent.ROOT))] = parent.history.stream_sha(path)
    return manifest, payloads


if __name__ == '__main__':
    parent.build = build
    parent.main()
