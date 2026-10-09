"""Strict suffix reader: distinguish declared packet from runtime source overlay."""
from pathlib import Path

import e2b_next_TRAIN20_suffix_readout_resume_20261008_v1 as original

require, sha = original.require, original.sha


def declared_packet(prep, executed):
    require(prep['packet']['source_sha256'] == prep['source_sha256'],
        'Prepared packet source map differs from prepared closure')
    require(all(executed['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items()),
        'A prepared source pin was changed or omitted')
    # The frozen GPU main archives its declared plan before applying this map to
    # prepared-packet.json. The original assess already verifies that exact overlay.
    require(executed['packet'] == prep['packet'], 'Original declared suffix packet changed')
    return True


def prepared():
    runtime = original.prepared()
    scope = runtime.assess.__globals__['admitted'].__globals__
    require(scope['_source_closed_packet'] is original.overlay.source_closed_packet,
        'Exact inherited packet comparison seam changed')
    scope['_source_closed_packet'] = declared_packet
    runtime.main.__globals__['__file__'] = str(Path(__file__).resolve())
    return runtime


if __name__ == '__main__': prepared().main()
