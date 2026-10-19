"""One bounded CPU→actual-event→model-cost→600 chain for native query witnesses."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import small_sft62_continue_once as shared
import small_sft62_qualify_once as qualification

ROOT, HELPERS, OUTPUT, QUEUE = shared.ROOT, shared.HELPERS, shared.OUTPUT, shared.QUEUE


def manifest(job, name, additions):
    for name_, expected in job['source_sha256'].items():
        if hashlib.sha256(Path(name_).read_bytes()).hexdigest() != expected:
            raise ValueError('CPU-pinned source changed: '+name_)
    for path in additions:
        job['source_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    shared.write(OUTPUT/name,job)


def main(existing_probe=None):
    deadline = time.monotonic()+10800
    path = OUTPUT/('native_stage_once_v2.json' if existing_probe else 'native_stage_once_v1.json')
    state = dict(pid=os.getpid(),phase='waiting_CPU',started_utc=datetime.now(timezone.utc).isoformat(),
        strict_milestone_qualified=False,purpose='One no-retry native-query cost/semantic qualification chain')
    shared.write(path,state)
    try:
        cpu = QUEUE/'jobs/small-sft62-native-query-CPU-20261019-v1'
        receipt = shared.wait_receipt(cpu,deadline)
        result = shared.read(cpu/'worker/result.json') if receipt.get('exit_code') == 0 else {}
        if not result.get('passed') or not result.get('clock_bracket_verified'):
            raise ValueError('Native query CPU build/state gate failed')
        extension = Path(result['extension'])
        source = shared.read(cpu/'job.json')['source_sha256']
        original = shared.read(OUTPUT/'observer_screen_manifest_v1.json')
        compressed = original['command'][original['command'].index('--compressible-extension')+1]
        runtime = [HELPERS/name for name in ('small_sft62_native_query_probe.py','small_sft62_native_query_run.py',
            'small_sft62_native_bracket.py','small_sft62_native_stage_once.py')]
        evidence = [extension,cpu/'worker/extension/result.json',cpu/'receipt.json',cpu/'worker/result.json']
        probe = dict(label='small-sft62-native-query-semantics-20261019-v1',kind='diagnostic',gpus=[0,2],
            cpu_threads=4,worker_threads=2,max_ram_gib=16,timeout_seconds=110,
            max_gpu_memory_mib={'0':4096,'2':4096},environment=original['environment'],
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HELPERS/'small_sft62_native_query_run.py'),
                '--output','{output}','--extension',str(extension)],source_sha256=dict(source),
            decision='Actual SM120/SM89 Torch-event/native-driver context, CLOCK_MONOTONIC brackets, GIL-independent completion and duplicate-handle lifetime tests after7CPU proofs/build. Diagnostic GEMMs are not useful training.110s4CPU2math16GiB, physical0/2leased/no6,2GiB Torch/4GiB board limits. No model changes or performance promotion.')
        state.update(phase='event_semantics',CPU_passed=True)
        shared.write(path,state)
        if existing_probe:
            directory = QUEUE/'jobs'/existing_probe
            pinned = shared.read(directory/'job.json')['source_sha256']
            for required in (extension,HELPERS/'small_sft62_native_completion.py',
                    HELPERS/'small_sft62_native_query_probe.py',HELPERS/'small_sft62_native_query_run.py'):
                if pinned.get(str(required)) != hashlib.sha256(required.read_bytes()).hexdigest():
                    raise ValueError('Existing event proof differs from the actual native runtime')
            state['event_proof_reused'] = existing_probe
        else:
            manifest(probe,'native_query_probe_manifest_v1.json',runtime+evidence)
            directory = qualification.enqueue('native_query_probe_manifest_v1.json',[])
        receipt = shared.wait_receipt(directory,deadline)
        if receipt.get('exit_code') != 0 or not shared.read(directory/'worker/result.json').get('passed'):
            raise ValueError('Actual event/context/GIL probe failed; no model cost job admitted')
        bracket = dict(original,label='small-sft62-native-query-model-bracket-20261019-v1',
            timeout_seconds=880,source_sha256=dict(source),
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HELPERS/'small_sft62_native_bracket.py'),
                '--output','{output}','--compressible-extension',compressed,'--completion-extension',str(extension)],
            decision='Full6GPU original2ms142bracket before/native-thread/after cost screen.3coldworkers each1warmup+2realupdates, original objective and400state/100gradient evidence; native event semantics passedbothclasses. Keep original37.289ms materiality and beat both controls/drift; no600 admission unless candidate<3.716589s andcost gatepasses.880s26CPU4math209GiBqueue/128GiBchild, original23/30GiB combinedcaps, noGPU6/models/Adam exports.')
        manifest(bracket,'native_query_model_bracket_manifest_v1.json',runtime+evidence+
            [directory/'receipt.json',directory/'worker/result.json'])
        state.update(phase='model_bracket',event_semantics_passed=True)
        shared.write(path,state)
        directory = qualification.enqueue('native_query_model_bracket_manifest_v1.json',[])
        receipt = shared.wait_receipt(directory,deadline)
        report = shared.read(directory/'worker/result.json') if receipt.get('exit_code') == 0 else {}
        if not report.get('cost_gate_passed'):
            raise ValueError('Original fullmodel cost/materiality gate failed; no600 retry admitted')
        sustained = dict(original,label='small-sft62-native-query-sustained600-20261019-v1',
            timeout_seconds=980,source_sha256=dict(source),
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HELPERS/'small_sft62_native_sustained.py'),
                '--output','{output}','--compressible-extension',compressed,'--completion-extension',str(extension)],
            decision='After actual event semantics and original material before/native/after fullmodel gate pass: one prospective600s/all10minute measurement at unchanged2ms/142bracket ledger using GIL-free query thread. All original usefulFLOPs/1124.1TF/s/communication/waits/state/23-30GiB caps; sameboardenergy; model arithmetic unchanged.980s26CPU4math209GiBqueue/controller128GiB, no6/no model binaries. Hardware byte counters remain unavailable; no strict milestone claim without them.')
        manifest(sustained,'native_query_sustained600_manifest_v1.json',runtime+evidence+
            [directory/'receipt.json',directory/'worker/result.json'])
        state.update(phase='sustained600',model_cost_passed=True)
        shared.write(path,state)
        directory = qualification.enqueue('native_query_sustained600_manifest_v1.json',[])
        receipt = shared.wait_receipt(directory,deadline)
        result = shared.read(directory/'worker/throughput-energy-readout.json') if receipt.get('exit_code') == 0 else {}
        if not result.get('throughput_all_windows_over_62_pct'):
            raise ValueError('Native query600 or a minute missed62; preserve result and inspect before any new job')
        state.update(phase='fresh_quality',throughput_all_windows_over62=True)
        shared.write(path,state)
        qualification.main(sustained_label=sustained['label'],state_name='qualification_native_v1.json')
        state.update(phase='terminal',finished_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path,state)
    except BaseException as error:
        state.update(phase='stopped',error=repr(error),stopped_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path,state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing-probe')
    arguments = parser.parse_args()
    main(arguments.existing_probe)
