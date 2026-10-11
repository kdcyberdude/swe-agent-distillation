"""Retain root metadata separately from the unchanged Python endpoint gate."""
import argparse
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

old = __import__('baseline32k-large-SFT600-observer-query600-root-v1')
HERE = old.HERE
REVIEW = HERE / 'baseline32k-large-SFT600-observer-query600-root-review-v2.json'
MANIFEST = HERE / 'baseline32k-large-SFT600-observer-query600-manifest-v2.json'


def write(path, value):
    if path == REVIEW:
        additional = value['additional_source_sha256']
        metadata = {name: digest for name, digest in additional.items()
                    if Path(name).suffix != '.py'}
        old.require(set(metadata) == {str(old.old.NATIVE_REVIEW), str(old.old.FULL_PROOF)},
                    'Only the two original root-checked metadata receipts')
        value = dict(value,
            additional_source_sha256={
                **{name: digest for name, digest in additional.items() if name not in metadata},
                str(Path(old.__file__).resolve()): old.sha(old.__file__),
                str(Path(__file__).resolve()): old.sha(__file__)},
            root_checked_metadata_sha256=metadata,
            metadata_scope='Checked at fresh root admission; not runtime Python endpoints.',
            prior_failed_admission=old.link(old.REVIEW))
    return old.worker.write(path, value)


worker = SimpleNamespace(**dict(vars(old.worker), write=write))
admit = FunctionType(old.admit.__code__, dict(old.admit.__globals__,
    worker=worker, REVIEW=REVIEW, MANIFEST=MANIFEST), 'admit')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        old.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46},
                    'Root CPU46 only')
        print(json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0}')
