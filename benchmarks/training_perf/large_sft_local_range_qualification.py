"""Bounded decoder then actual-wire qualification for local online forward.

The controller runs each GPU decoder in a fresh process and stops on failure.
The unchanged packet proof follows only after both decoder proofs pass. No
model training, frozen-model export, MFU or quality qualification occurs here.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import FunctionType,SimpleNamespace


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def bootstrap_source():
    try:from . import large_sft_shared_local_stage_probe as parent
    except ImportError:import large_sft_shared_local_stage_probe as parent
    original=parent.source();before='cap=(28 if card==5 else 23)*2**30';after='cap=(28 if card==5 else 22)*2**30'
    assert original.count(before)==1
    source=original.replace(before,after,1);assert source.replace(after,before,1)==original
    return source


def validate_sources(plan):
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path


def stage(plan,output):
    validate_sources(plan)
    assert plan['physical_gpu'] in (2,5)
    record=plan['local_range_forward_operation'];assert sha(record['path'])==record['sha256']
    operation=read(record['path']);assert operation['complete'] and operation['complete_physical_GPUs']==[3,0]
    assert operation['all_tested_centered_full_range_words_exact'] and operation['all_tested_ring_visits_and_no_timed_compilation_passed']
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8';os.environ['CUDA_DEVICE_MAX_COPY_CONNECTIONS']='8'
    try:
        from . import large_sft_shared_local_stage_probe as parent
        from . import large_sft_local_range_binding as forward
        from . import large_sft_reused_proof_inputs as inputs
    except ImportError:
        import large_sft_shared_local_stage_probe as parent
        import large_sft_local_range_binding as forward
        import large_sft_reused_proof_inputs as inputs
    import torch
    assert not torch.cuda.is_initialized()
    prototype=SimpleNamespace(**{**vars(parent._stage),'source':bootstrap_source,'__doc__':__doc__})
    execute=FunctionType(parent._run.__code__,{**parent._run.__globals__,'stage':prototype},'run')
    retained=plan.get('retained_represented_inputs')
    rebuilding=plan.get('rebuild_retired_inputs',False)
    assert bool(retained)!=bool(rebuilding)
    if rebuilding:assert plan['physical_gpu']==2,'Rebuild once, then reuse the first card inputs'
    reuse=inputs.binding(torch,output,retained,sha=sha) if retained else nullcontext([])
    with forward.reference_controls() as controls,forward.binding() as bound,reuse as reused:
        execute(plan,output,'stage')
    report=read(output/'result.json');assert report['complete'] and report['passed']
    assert bound['restored'] and not bound['failed'] and controls['restored']
    cap=(22 if plan['physical_gpu']==2 else 28)*2**30
    assert report['allocator_cap_bytes']==cap and report['peak_GPU_reserved_bytes']<=cap
    if rebuilding:
        assert not reused
        for field,key in (('inputs','document0'),('document1_inputs','document1')):
            input_record=report[field];assert not Path(input_record['path']).is_symlink()
            assert sha(input_record['path'])==input_record['sha256']==plan['expected_represented_input_sha256'][key]
    else:assert len(reused)==2 and all(row['symlink'] and row['all_words_checked'] for row in reused)
    report.update(schema='large_sft_local_range_decoder_rolling_v1',local_range_binding=bound,full_centered_reference_binding=controls,
        reused_represented_inputs=reused,rebuilt_retired_inputs=rebuilding,reference_attention='unchanged_centered_full_document_forward_and_original_native_VJP',
        attention_backward_changed=False,arithmetic_correspondence_only=True,local_range_operation=record,
        model_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    write(output/'result.json',report)


def wire(plan,output):
    validate_sources(plan)
    try:
        from . import large_sft_host_relay_wire_probe as parent
        from . import large_sft_reused_proof_inputs as inputs
    except ImportError:
        import large_sft_host_relay_wire_probe as parent
        import large_sft_reused_proof_inputs as inputs
    import torch
    rank=int(os.environ['LOCAL_RANK']);directory=output/f'rank{rank}'
    with inputs.binding(torch,directory,{'base_pattern.safetensors':plan['retained_base_pattern']},sha=sha) as reused:
        parent.run(plan,output)
    report=read(directory/'result.json');assert report['passed'] and report['all_packet_bits_exact']
    assert len(reused)==1 and reused[0]['all_words_checked'] and reused[0]['symlink']
    report['reused_base_pattern']=reused;write(directory/'result.json',report)


def controller(plan,output):
    validate_sources(plan);decoder_only=plan.get('mode')=='decoder_only'
    assert plan['worker_seconds']==(520 if decoder_only else 640) and len(plan['stage_plans'])==2
    assert not decoder_only or 'wire_plan' not in plan
    signal.alarm(plan['worker_seconds']);output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_local_range_qualification_v1',complete=False,passed=False,stages=[],wire=None,
        source_sha256=plan['source_sha256'],model_admitted=False,MFU_qualified=False,training_quality_qualified=False)
    write(output/'result.json',report)
    try:
        for record in plan['stage_plans']:
            assert sha(record['path'])==record['sha256'];child=read(record['path']);card=child['physical_gpu']
            destination=output/f'gpu{card}'
            completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--mode','stage','--plan',record['path'],'--output',str(destination)],timeout=255)
            report['stages'].append(dict(physical_gpu=card,exit_code=completed.returncode,path=str(destination/'result.json')))
            write(output/'result.json',report);assert completed.returncode==0,'Decoder qualification failed; later proofs not started'
        if not decoder_only:
            record=plan['wire_plan'];assert sha(record['path'])==record['sha256']
            destination=output/'wire'
            completed=subprocess.run([str(Path(sys.executable).parent/'torchrun'),'--standalone','--nnodes=1','--nproc-per-node=6','--max-restarts=0',
                str(Path(__file__).resolve()),'--mode','wire','--plan',record['path'],'--output',str(destination)],timeout=145)
            report['wire']=dict(exit_code=completed.returncode,path=str(destination));write(output/'result.json',report)
            assert completed.returncode==0,'Wire qualification failed'
        report['decoder_only']=decoder_only
        report.update(complete=True,passed=True)
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';raise
    finally:
        signal.alarm(0);write(output/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('controller','stage','wire'),default='controller')
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();globals()[args.mode](read(args.plan),args.output)
