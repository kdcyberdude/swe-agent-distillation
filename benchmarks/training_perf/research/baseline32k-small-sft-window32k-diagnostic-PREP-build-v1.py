"""Current actual warmup fixture header/metadata only; no authority/payload."""
import argparse
import ast
import copy
from pathlib import Path
import struct

worker=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v1')
controller=__import__('baseline32k-small-sft-window32k-diagnostic-controller-v1')
HERE,ROOT=worker.HERE,worker.ROOT
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-native-window32K-pilot-v1'
PROOF=HERE/(worker.PREFIX+'CPUproof-v1.json')


def sources():
    pending=[Path(__file__).resolve(),worker.ENTRY,Path(controller.__file__).resolve(),
        HERE/(worker.PREFIX+'CPUproof-v1.py')];seen=set()
    while pending:
        path=pending.pop()
        if path in seen:continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='__import__' and node.args:
                name=node.args[0]
                if isinstance(name,ast.Constant) and isinstance(name.value,str):
                    target=HERE/(name.value+'.py')
                    if target.is_file():pending.append(target.resolve())
    return {str(path):worker.sha(path) for path in seen}


def build():
    value=copy.deepcopy(worker.read(worker.old.PREP))
    directory=JOB/'worker/warmup-local33';metadata=directory/'metadata.json';payload=directory/'operands.safetensors'
    before=worker.stable_stat(payload)
    with payload.open('rb') as file:
        size=struct.unpack('<Q',file.read(8))[0];worker.require(0<size<65536,'Bounded actual header')
        header=__import__('json').loads(file.read(size))
    worker.require(worker.stable_stat(payload)==before,'Actual header stat unchanged')
    meta=worker.read(metadata);readout=HERE/'baseline32k-small-SFT-native-window-pilot-readout-v1.json'
    worker.require(meta['payload']==dict(path=str(payload),bytes=428806584,
        sha256='aec751dcef64177efa7c7cacaab4c59524cb657c127a336234d549ce37c0daf2'),'Actual retained current32K operand identity')
    proposal=HERE/(worker.PREFIX+'proposal-v1.json')
    value.update(schema='current32K_local_native_window_complete_VJP_PREP_v1',
        job_label='baseline32k-small-SFT-local32K-window-diagnostic-AD102-v1',
        cohort='current32K_candidate_warmup_layer33_same_input_operation_only',execution=worker.EXECUTION,
        timeout_seconds=90,cost=worker.operation.LIMITS,policy=worker.operation.POLICY,
        fixture_manifest=dict(path=str(metadata),sha256=worker.sha(metadata)),fixture_metadata=meta,
        fixture_payload=dict(path=str(payload),bytes=428806584),payload_bytes=428806584,
        fixture_stable_stat={str(payload):before},fixture_header={k:v for k,v in header.items() if k!='__metadata__'},
        represented_payload_sha256=meta['payload']['sha256'],mask_source_derived=True,mask_captured=False,
        ordinary_deterministic_algorithms=False,
        closed_failed_pilot=dict(receipt=dict(path=str(JOB/'receipt.json'),sha256=worker.sha(JOB/'receipt.json')),
            readout=dict(path=str(readout),sha256=worker.sha(readout)),outer_exit1_accuracy_rejection_retained=True),
        incoming_layout='Exact captured BTHD strides restored, no historical layout inference',
        reference='Original native complete BF16 VJP on exact currentQKV/incoming, source-derivedBOOLmask; no absoluteFP32 oracle.',
        decision='Does actual32K ordinaryFalse window default backward diverge from native and does onlyS1 restore agreement? CompleteVJP, no model rerun or timing/quality promotion.',
        current32K_MFU_qualified=False,runtime_or_numerical_qualified=False)
    value['source_sha256'].update(worker.read(proposal)['source_sha256'])
    value['source_sha256'].update(sources())
    value['source_sha256'][str(proposal)]=worker.sha(proposal)
    value['source_proof']={}
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:
        value=build();value['source_proof'][str(PROOF)]=worker.sha(PROOF);worker.write(worker.PREP,value)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
