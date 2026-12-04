"""One bounded named-receipt continuation; enqueue CPU readout only after capture."""
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import time

import small_sft62_continue_once as shared
import small_sft62_qualify_once as qualification


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


if __name__ == '__main__':
    path = shared.OUTPUT/'local_finish_once_v1.json'
    state = dict(pid=os.getpid(),phase='waiting_local_capture',
        started_utc=datetime.now(timezone.utc).isoformat())
    shared.write(path,state)
    deadline = time.monotonic()+10800
    try:
        diagnostic = shared.QUEUE/'jobs/small-sft62-common-init-local-diagnostic-20261019-v2'
        receipt = shared.wait_receipt(diagnostic,deadline)
        if receipt.get('exit_code') != 0 or not shared.read(diagnostic/'worker/result.json')['passed']:
            raise ValueError('Actual local capture failed; no analysis retry admitted')
        files = [diagnostic/'receipt.json',diagnostic/'worker/result.json']
        for case in ('native_before','RMS','native_after'):
            folder = diagnostic/'worker'/case
            files += [folder/'result.json',folder/'rank2.decoder-samples.safetensors']
            for rank in range(6):
                files += [folder/f'rank{rank}.local-capture.json',
                    folder/f'rank{rank}.local-gradients.safetensors',folder/f'rank{rank}.gradients.safetensors']
        manifest = shared.OUTPUT/'local_diagnostic_inputs_v1.json'
        shared.write(manifest,dict(files_sha256={str(p):sha(p) for p in files},
            scope='Original completed local diagnostic files; numerical evidence only, no model weights'))
        old = shared.QUEUE/'jobs/small-sft62-common-init-local-readout-CPU-20261019-v1'
        failed = shared.read(old/'receipt.json')
        if (failed.get('exit_code') != 1 or 'FileNotFoundError' not in (old/'log.txt').read_text()
                or str(diagnostic/'worker/result.json') not in (old/'log.txt').read_text()):
            raise ValueError('Only the known premature CPU admission is superseded')
        job = shared.read(old/'job.json')
        script = shared.HELPERS/'small_sft62_local_readout.py'
        job['source_sha256'][str(script)] = sha(script)
        for p in (manifest,diagnostic/'receipt.json',diagnostic/'worker/result.json',Path(__file__)):
            job['source_sha256'][str(p)] = sha(p)
        job['label'] = 'small-sft62-common-init-local-readout-CPU-20261019-v2'
        job['command'] += ['--inputs',str(manifest)]
        job['decision'] += ' Preserveprematurev1CPUfailure: now enqueueonlyafter actualGPUreceipt, pinrawnumericalSHAmanifest (withoutduplicatingbinaryevidence), andjoinall3600localtensorhashes/originalreducedhashes. No GPUrepeat.'
        name = 'local_divergence_readout_manifest_v2.json'
        shared.write(shared.OUTPUT/name,job)
        state.update(phase='CPU_readout')
        shared.write(path,state)
        directory = qualification.enqueue(name,[])
        receipt = shared.wait_receipt(directory,deadline)
        state.update(phase='terminal',receipt=receipt,
            finished_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path,state)
    except BaseException as error:
        state.update(phase='stopped',error=repr(error),stopped_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path,state)
        raise
