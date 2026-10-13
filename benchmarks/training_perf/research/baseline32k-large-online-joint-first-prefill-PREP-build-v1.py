"""Build held source/resource metadata; never author root admission or dispatch."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-online-joint-first-prefill-'
LABEL=PREFIX+'v1'
ROOT=HERE.parents[2]
BASE=Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197')


def sha(path):
    path=Path(path);before=path.stat();assert before.st_size<=32*2**20
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
    return hashlib.sha256(raw).hexdigest()


def build():
    original_path=HERE/'baseline32k-large-joint-first-prefill-PREP-v1.json'
    original=json.loads(original_path.read_text());result=dict(original)
    proof_path=HERE/(PREFIX+'CPUproof-v1.json');proof=json.loads(proof_path.read_text())
    assert proof['passed'] and proof['CPU_only'] and not proof['CUDA_initialized'] and proof['check_count']==59
    sources=dict(original['source_sha256'])
    sources[str(original_path)]=sha(original_path)
    for name in ('binding','worker','controller','selected-reference','CPUproof','PREP-build'):
        path=HERE/(PREFIX+name+'-v1.py');sources[str(path)]=sha(path)
    sources[str(proof_path)]=sha(proof_path)
    assert all(sources[path]==digest for path,digest in proof['source_sha256'].items())
    short_readout=HERE/'baseline32k-D512-online-GQA-prefill-closed-readout-v2.json'
    long_readout=HERE/'baseline32k-D512-online-GQA-prefill-long-shape-closed-readout-v1.json'
    qualified=json.loads(long_readout.read_text());assert qualified['actor_parent_closed_pass'] and qualified['owned_consumer_removed']
    ref=next(x for x in qualified['evidence'] if x['path'].endswith('/probe/result.json'))
    assert sha(ref['path'])==ref['sha256']
    for path in [short_readout,long_readout,HERE/'baseline32k-D512-online-GQA-prefill-candidate-v2.py',
                 HERE/'baseline32k-D512-online-GQA-prefill-long-shape-worker-v1.py',
                 HERE/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-worker-v1.py',
                 HERE/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-PREP-v1.json',
                 HERE/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-controller-v1.py']:
        sources[str(path)]=sha(path)
    for item in qualified['evidence']+qualified['source_pins']:
        assert sha(item['path'])==item['sha256'];sources[item['path']]=item['sha256']
    mounts=[dict(m) for m in original['read_only_model_mounts']]
    for mount in mounts:
        if mount['container_path']=='/input/joint_first_prefill_binding.py':mount['host_path']=str(HERE/(PREFIX+'binding-v1.py'))
    mounts.extend([
        dict(host_path=str(HERE/'baseline32k-D512-online-GQA-prefill-candidate-v2.py'),container_path='/input/online-D512-v2.py'),
        dict(host_path=str(HERE/(PREFIX+'selected-reference-v1.py')),container_path='/input/online_joint_selected_reference.py'),
        dict(host_path=ref['path'],container_path='/input/qualified-online-SM12.0.json')])
    assert len({x['container_path'] for x in mounts})==len(mounts)
    future_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-D512-online-GQA-prefill-long-shape-GPU4-v1'
    result.update(schema='baseline32k_large_online_joint_first_prefill_PREP_v1',created_UTC=datetime.now(timezone.utc).isoformat(),
        default_off=True,dispatch_allowed=False,status='CPU_SOURCE_READY_SM89_LONG_PASS_AND_FRESH_ROOT_ADMISSION_HELD',
        decision='Can the original native B2/S31488 complete model/cache/LM-head prefill return after qualified local D256 streaming plus direct original-mask online GQA8 D512 forward?',
        why_cheaper_evidence_insufficient='The preceding joint native-mask prefill completed five local layers then CUDA-OOMed duplicating global BF16 bias; the online primitive avoids that conversion and KVrepeat. Paid synthetic full-shape operation evidence cannot establish original model lifetimes, actual cache-mask contents or complete decoder/head return. No actor sampling/BW/full training is needed for this capacity decision.',
        source_sha256=sources,CPUproof=dict(path=str(proof_path),sha256=sha(proof_path),checks=proof['check_count'],CPU_Torch_version=proof['CPU_Torch_version'],CUDA_initialized=False),
        queue_label=LABEL,consumer_seconds=180,parent_seconds=200,queue_seconds=220,
        parent_deadline_scope='200s soft parent;220s hard outer queue;180s consumer+5s kill',
        worker=dict(path=str(HERE/(PREFIX+'worker-v1.py')),sha256=sources[str(HERE/(PREFIX+'worker-v1.py'))]),
        controller=dict(path=str(HERE/(PREFIX+'controller-v1.py')),sha256=sources[str(HERE/(PREFIX+'controller-v1.py'))]),
        ROOT_admission_path=str(HERE/(PREFIX+'admitted-v1.json')),private_cache_path=str(BASE/(LABEL+'-cache')),
        read_only_model_mounts=mounts,
        root_basis_template_HELD=dict(schema='baseline32k_online_joint_first_prefill_basis_v1',root_authorized_prefill_screen=False,
            owned_operation_cleanup_verified=False,primitive_source_sha256=sources[str(HERE/'baseline32k-D512-online-GQA-prefill-candidate-v2.py')],
            binding_source_sha256=sources[str(HERE/(PREFIX+'binding-v1.py'))],reference_source_sha256=sources[str(HERE/(PREFIX+'selected-reference-v1.py'))],
            closed_long_operations=[dict(path='/input/qualified-online-SM12.0.json',sha256=ref['sha256'],SM=[12,0],worker_sha256=sources[str(HERE/'baseline32k-D512-online-GQA-prefill-long-shape-worker-v1.py')])]),
        root_basis_new_mount_required='/input/online-D512-basis.json',
        root_basis_authoring='ROOT ONLY after fresh admission: join actual SM89 queue/controller/source/cleanup closure, add second raw closed long-operation reference to basis and both source union/RO mounts, then set owned_operation_cleanup_verified and root_authorized_prefill_screen true. Old bias basis is not used.',
        pending_SM89_long_evidence=dict(status='Unknown until actual closed receipt/result/controller join; not a prior PASS',queue_job=str(future_job),
            result_path=str(future_job/'worker/probe/result.json'),required_new_mount='/input/qualified-online-SM8.9.json',
            expected_worker_sha256=sources[str(HERE/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-worker-v1.py')]),
        primitive_precision='BF16 QKV/QK and BF16 P*V tensor-core dots; FP32 online m,l,O and natural-log LSE. Arithmetic change, no backward/training-quality qualification.',
        actual_model_verification=dict(first_owned_global_call_per_used_device=True,query_rows=[0,15,16,511,1023,16384,31487],
            original_QKV_mask_pointer_preserved=True,reference='Paid grouped GPUFP32/TF32False selected rows, explicit empty-row zero/LSE-negative-infinity extension CPU verified',
            tolerances=dict(selected_FW_relative_L2=.01,maximum_absolute_error_over_reference_RMS=.25,LSE_absolute_error=.005),
            extra_cost='Verification-only selected-row GPU work, scalar/selected-row CPU transfers and synchronization; no bulk QKV/mask/model offload; selected-reference checks do not prove full output accuracy',
            device_context='Explicit query.device context for candidate and reference; prior current device restored',
            full_output_finiteness=None,full_model_backward=None),
        minimal_change=['Keep native local complete mask predicate and paid D256 streamed core exact','Only ten exactly captured native global D512 attention modules use direct original boolmask/unrepeated KV online forward','Selected actual-model row agreement per used device; diagnostic only','Keep exact inherited entire original _prefill delegation then private stop before sampling','Copy-only parent all7 own FDs and current sources/owners; bounded diagnostic 180/200/220'],
        root_command=['uv','run','--offline','--no-project','--python',str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),'--run','--output',str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL/'worker')],
        held_dependencies=['Actual SM89/GPU4 full-shape operation PASS and verified own cleanup/source pins','Fresh ROOT AP and both-arch online basis plus current exact-source RO mounts','Fresh boot/copy-runtime/stat/source/owner/all7 actual inherited FD proofs','All six leases free or queued diagnostic isolation admitted by ROOT','Fresh NVML per-device caps+512MiB margin/disk14GiB floor','Actual per-shard candidate/reference execution and full decoder+LM-head return','Backward/learner/update/quality/sustained600s MFU/DRAM/PCIe/energy remain unqualified'])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true')
    if parser.parse_args().build:
        output=HERE/(PREFIX+'PREP-v1.json');assert not output.exists()
        result=build();output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(status=result['status'],source_count=len(result['source_sha256']),sha256=sha(output))))
    else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
