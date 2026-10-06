"""Worker-local opt-in hook; no installed package is edited."""
import json
import os
from pathlib import Path
import sys

if os.environ.get('APV3_HEAD1470_INSTRUMENT') == '1':
    os.environ['APV3_HEAD1470_PATCH_ACTIVE'] = '0'
    try:
        from apv3_server_head1470_instrument import install
        install()
    except BaseException as error:
        path = Path(os.environ.get('APV3_HEAD1470_CAPTURE', '/tmp/head147.json'))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_name('instrument_error_' + str(os.getpid()) + '.json').open('x') as stream:
                json.dump({'pid': os.getpid(), 'type': type(error).__name__,
                           'message': str(error)[:1024]}, stream)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            os._exit(78)
