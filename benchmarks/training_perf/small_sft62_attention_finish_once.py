"""Quiet bounded named-receipt continuation: CPU, one capture, CPU, one VJP screen."""
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import time

import small_sft62_continue_once as shared
import small_sft62_qualify_once as qualification


if __name__ == '__main__':
    path = shared.OUTPUT/'attention_finish_once_v3.json'
    deadline = time.monotonic()+10800
    state = dict(pid=os.getpid(),phase='waiting_CPU_observer',
                 started_utc=datetime.now(timezone.utc).isoformat())
    shared.write(path,state)
    try:
        cpu = shared.QUEUE/'jobs/small-sft62-actual-attention-observer-CPU-20261019-v3'
        receipt = shared.wait_receipt(cpu,deadline)
        if receipt.get('exit_code') != 0 or not shared.read(cpu/'worker/result.json')['passed']:
            raise ValueError('Actual CPU observer gate failed; stop without CUDA')
        state['phase'] = 'capture'
        shared.write(path,state)
        capture = qualification.enqueue('attention_capture_manifest_v3.json',
            [cpu/'receipt.json',cpu/'worker/result.json',cpu/'worker/pytest.xml'])
        receipt = shared.wait_receipt(capture,deadline)
        if receipt.get('exit_code') != 0 or not shared.read(capture/'worker/result.json')['passed']:
            raise ValueError('Actual numerical capture failed; preserve and stop')
        reference = shared.QUEUE/'jobs/small-sft62-actual-attention-reference-CPU-20261019-v1'
        receipt = shared.wait_receipt(reference,deadline)
        if receipt.get('exit_code') != 0 or not shared.read(reference/'worker/result.json')['passed']:
            raise ValueError('Actual CPU reference gate failed; no VJP candidate admitted')
        inputs = [capture/'receipt.json',capture/'worker/result.json']
        for rank in (0,2):
            inputs += [capture/f'worker/native/rank{rank}.attention-capture.json',
                       capture/f'worker/native/rank{rank}.local33.safetensors']
        manifest = shared.OUTPUT/'attention_probe_inputs_v3.json'
        hashes = {}
        for item in inputs:
            with item.open('rb') as handle:
                hashes[str(item)] = hashlib.file_digest(handle,'sha256').hexdigest()
        shared.write(manifest,dict(files_sha256=hashes,model_binaries=False))
        state['phase'] = 'actual_VJP_screen'
        shared.write(path,state)
        probe = qualification.enqueue('attention_probe_manifest_v3.json',
            [manifest,reference/'receipt.json',reference/'worker/result.json',*inputs])
        receipt = shared.wait_receipt(probe,deadline)
        state.update(phase='terminal',receipt=receipt,
            finished_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path,state)
    except BaseException as error:
        state.update(phase='stopped',error=repr(error),stopped_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path,state)
        raise
