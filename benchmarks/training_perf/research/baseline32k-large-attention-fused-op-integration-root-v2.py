"""Separate decoder binary fingerprint from the original Python endpoint gate."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
old = __import__('baseline32k-large-attention-fused-op-integration-root-v1')
worker = old.worker
edits = [
    ("('root-review-v1.json', 'manifest-v1.json')", "('root-review-v2.json', 'manifest-v2.json')"),
    ("    additional.update({str(path): sha(path) for path in endpoints})",
     "    additional.update({str(path): sha(path) for path in endpoints if path.suffix == '.py'})\n"
     "    additional[str(Path(old.__file__).resolve())] = sha(old.__file__)\n"
     "    binaries = {str(path): sha(path) for path in endpoints if path.suffix != '.py'}"),
    ("    require(all(sha(path) == digest for path, digest in sources.items()), 'Actual unchanged installed and operation sources')",
     "    require(all(sha(path) == digest for path, digest in {**sources, **binaries}.items()), 'Actual unchanged source endpoints and root-observed decoder binary')"),
    ("            reviewed_source_sha256=sources, current_owner_snapshot=owners, current_queue_snapshot=queue,",
     "            reviewed_source_sha256=sources, additional_decoder_binary_sha256=binaries,\n"
     "            decoder_binary_scope='Root-time fingerprint; original worker gate verifies Python endpoints, not this binary.',\n"
     "            current_owner_snapshot=owners, current_queue_snapshot=queue,"),
]
admit = worker.operation.numeric.private(old.admit, edits,
    dict(old.admit.__globals__, old=old, __file__=__file__))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46},
                       'Root-only fresh CPU46 admission')
        print(json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"fixture_payload_reads":0}')
