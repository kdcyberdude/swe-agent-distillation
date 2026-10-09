"""Actual closed metadata archive gate plus exact inverse and flag negatives; no q/outcomes."""
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
PREFIX='grpo31-TRAIN7-independent-epoch0-resume-20261008'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def run():
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**2,128*1024**2))
    began=time.monotonic();out=HERE/(PREFIX+'-readout-v4-CPU-source-proof-v1.json')
    if out.exists() or sorted(os.sched_getaffinity(0))!=[45]:raise ValueError('Fresh CPU45 proof required')
    result=dict(schema='grpo31_TRAIN7_epoch0_exact_actual_archive_flags_CPU_proof_v1',status='FAILED',
        GPU_calls=0,HTTP_calls=0,payload_math=0,episode_results_or_rewards_read=False)
    try:
        import grpo31_TRAIN7_readout_v4_resume_20261008 as reader
        tree,seams=reader.epoch0_archive_tree();namespace=reader.prepared(0)
        GPUplan=namespace['GPU_PLAN'];manifest=HERE/(PREFIX+'-manifest-v2.json')
        spec=dict(GPU_manifest=dict(path=str(manifest),sha256=sha(manifest)),
                  GPU_admitted_plan=dict(path=str(GPUplan),sha256=sha(GPUplan)))
        # Execute the real repaired archive gate through all original current
        # AND archived source/queue/device/resource/admission checks. This does
        # not invoke complete_result_gate, audit, q, CURRENT or episode reads.
        plan,job,receipt=namespace['archive_gate'](spec)
        held=json.loads(namespace['MANIFEST_PREP'].read_text())
        expression=compile(ast.parse(reader.NEW_FLAGS,mode='eval'),__file__,'eval')
        if not eval(expression,dict(job=job,prepared_manifest=held)):
            raise ValueError('Positive actual flags rejected')
        negatives=[]
        for key,value in [('default_off',True),('dispatch_admitted',False),('dispatch_allowed',False)]:
            damaged=dict(job);damaged[key]=value
            if eval(expression,dict(job=damaged,prepared_manifest=held)):
                raise ValueError('Damaged actual flag accepted: '+key)
            negatives.append(key)
        original1=reader.prior.prepared(1);fresh1=reader.prepared(1)
        if fresh1['archive_gate'].__code__.co_code!=original1['archive_gate'].__code__.co_code:
            raise ValueError('Future original archive guard changed')
        sys.argv=[str(Path(reader.__file__))]
        with contextlib.redirect_stdout(io.StringIO()) as printed:reader.main()
        if 'DEFAULT_OFF' not in printed.getvalue():raise ValueError('Actual default-off CLI failed')
        if any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton')):
            raise ValueError('Framework import in metadata proof')
        result.update(status='PASS',exact_AST_inverse_outside_worker_identity_and_two_actual_flags=True,
            source_seams=seams,actual_closed_archive_gate_PASS=True,
            actual_original_source_archive_entries_verified=len(job['source_sha256']),
            actual_GPU_plan=spec['GPU_admitted_plan'],actual_GPU_manifest=spec['GPU_manifest'],
            actual_queue_exit_code=receipt['exit_code'],flag_negatives_rejected=negatives,
            future_epoch1_original_archive_body_unchanged=True,actual_default_off_CLI_PASS=True,
            new_reader=dict(path=str(Path(reader.__file__)),sha256=sha(reader.__file__)),
            proof_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)))
    except BaseException as error:result['first_error']=type(error).__name__+': '+str(error)
    result.update(elapsed_seconds=time.monotonic()-began,CPU_affinity=sorted(os.sched_getaffinity(0)),
        hard_AS_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
        actual_RSS_peak_bytes=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024)
    with out.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],output=str(out),sha256=sha(out),elapsed_seconds=result['elapsed_seconds'],first_error=result.get('first_error'))))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(run())
